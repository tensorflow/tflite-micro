# Copyright 2026 The TensorFlow Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unified TFLite model manipulation module.

Provides a clean API for creating, reading, and modifying TFLite models.
"""

import collections
import copy
from dataclasses import dataclass
from typing import Optional, Union, List
import numpy as np
import flatbuffers
from tflite_micro.tensorflow.lite.micro.python import (
  schema_py_generated as tflite,
)
from tflite_micro.tensorflow.lite.micro.tools import tensor_type

# The file identifier declared by schema.fbs, at bytes 4-7 of a
# finished .tflite flatbuffer. Loaders such as the TfLite interpreter
# verify it before reading the model.
_TFLITE_FILE_IDENTIFIER = b"TFL3"

# The alignment schema.fbs declares for Buffer.data with force_align.
_BUFFER_DATA_ALIGNMENT = 16


class _BufferList(list):
  """Custom list that auto-sets buffer.index on append.

  When a buffer is appended, automatically sets buffer.index to its position.
  This enables append-only workflows to work seamlessly.
  """

  def append(self, buf):
    """Append buffer and auto-set its index."""
    buf.index = len(self)
    super().append(buf)


@dataclass
class Buffer:
  """Buffer holding tensor data.

  The index field indicates the buffer's position in the model's buffer array.
  It is automatically populated during:
  - read(): Set from flatbuffer
  - build(): Set during compilation
  - model.buffers.append(): Auto-set to len(model.buffers) - 1

  The index may become stale after:
  - Deleting buffers from model.buffers
  - Reordering buffers in model.buffers

  For append-only workflows (the common case), buffer.index can be trusted.
  """

  data: bytes
  index: Optional[int] = None

  def __len__(self):
    return len(self.data)

  def __bytes__(self):
    return self.data


@dataclass
class Quantization:
  """Quantization parameters helper."""

  scales: Union[float, List[float]]
  zero_points: Union[int, List[int]] = 0
  axis: Optional[int] = None

  def to_tflite(self) -> tflite.QuantizationParametersT:
    """Convert to TFLite schema object."""
    q = tflite.QuantizationParametersT()

    # Normalize to lists
    scales = (
      [self.scales] if isinstance(self.scales, (int, float)) else self.scales
    )
    zeros = (
      [self.zero_points]
      if isinstance(self.zero_points, int)
      else self.zero_points
    )

    q.scale = scales
    q.zeroPoint = zeros
    if self.axis is not None:
      q.quantizedDimension = self.axis

    return q


def _fields_equal(a, b) -> bool:
  """Compare two values recursively, including flatbuffer objects.

  Sequences compare elementwise. Objects with fields, such as the
  schema's flatbuffer classes, compare field by field, so fields
  unknown to this module still participate.
  """
  if isinstance(a, (list, tuple, np.ndarray)) and isinstance(
    b, (list, tuple, np.ndarray)
  ):
    return np.array_equal(a, b)
  if hasattr(a, '__dict__') and hasattr(b, '__dict__'):
    if type(a) is not type(b):
      return False
    keys = vars(a).keys() | vars(b).keys()
    return all(
      _fields_equal(getattr(a, k, None), getattr(b, k, None)) for k in keys
    )
  return a == b


class Tensor:
  """Tensor specification wrapping a TensorT flatbuffer object.

  Provides clean APIs for common fields (shape, dtype, name, buffer,
  quantization) while preserving all other TensorT fields during
  read-modify-write.

  Supports both buffer= and data= parameters for flexibility:
  - buffer=: Explicitly provide a Buffer object (can be shared between tensors)
  - data=: Convenience parameter that auto-creates a Buffer

  Cannot specify both buffer and data at initialization.
  """

  def __init__(
    self,
    shape=None,
    dtype=None,
    buffer=None,
    data=None,
    quantization=None,
    name=None,
    _fb: tflite.TensorT = None,
  ):
    """Initialize Tensor.

    Args:
        shape: Tensor shape as tuple
        dtype: TensorType enum value
        buffer: Optional Buffer object (for explicit buffer sharing)
        data: Optional numpy array or bytes (convenience, creates Buffer)
        quantization: Optional Quantization object
        name: Optional tensor name
        _fb: Optional TensorT for wrapping existing flatbuffer object

    Raises:
        ValueError: If both buffer and data are specified
    """
    if data is not None and buffer is not None:
      raise ValueError("Cannot specify both data and buffer")

    # Use provided TensorT or create new one
    self._fb = _fb if _fb is not None else tflite.TensorT()
    self._index = None

    # Buffer object (managed separately; _fb.buffer is just an index)
    self.buffer = buffer

    # Quantization object (managed separately; synced to _fb on compile)
    self.quantization = quantization

    # Set fields if provided (these override any values in _fb)
    if shape is not None:
      self.shape = shape
    if dtype is not None:
      self.dtype = dtype
    if name is not None:
      self.name = name

    # Convert data to buffer if provided
    if data is not None:
      buf_data = data if isinstance(data, bytes) else data.tobytes()
      self.buffer = Buffer(data=buf_data)

  @property
  def shape(self) -> tuple:
    """Tensor shape as a tuple of ints."""
    # A read model's TensorT stores the shape as a numpy array, whose
    # elements are numpy integers.
    if self._fb.shape is None:
      return ()
    return tuple(int(d) for d in self._fb.shape)

  @shape.setter
  def shape(self, value):
    self._fb.shape = list(value)

  @property
  def dtype(self) -> tflite.TensorType:
    """Tensor data type."""
    return self._fb.type

  @dtype.setter
  def dtype(self, value: tflite.TensorType):
    self._fb.type = value

  @property
  def name(self) -> Optional[str]:
    """Tensor name for debugging."""
    n = self._fb.name
    if isinstance(n, bytes):
      return n.decode('utf-8')
    return n

  @name.setter
  def name(self, value: Optional[str]):
    self._fb.name = value

  @property
  def is_variable(self) -> bool:
    """True when kernels keep state in the tensor across invocations."""
    return bool(self._fb.isVariable)

  @is_variable.setter
  def is_variable(self, value: bool):
    self._fb.isVariable = value

  @property
  def array(self) -> Optional[np.ndarray]:
    """Get tensor data as properly-shaped numpy array.

    Returns:
        numpy array with shape matching tensor.shape and dtype matching
        tensor.dtype, or None if tensor has no data.

    For low-level byte access, use tensor.buffer.data instead.
    """
    if self.buffer is None:
      return None
    return np.frombuffer(
      self.buffer.data, dtype=tensor_type.to_numpy(self.dtype)
    ).reshape(self.shape)

  @array.setter
  def array(self, value: np.ndarray):
    """Set tensor data from numpy array.

    Args:
        value: New tensor data as numpy array. Will be converted to bytes
               using tobytes() and stored in the buffer.

    Creates a new Buffer if tensor has no buffer, or updates the existing
    buffer's data in place.

    For low-level byte access, use tensor.buffer.data instead.
    """
    buf_data = value.tobytes()
    if self.buffer is None:
      self.buffer = Buffer(data=buf_data)
    else:
      self.buffer.data = buf_data

  def copy(self, name: Optional[str] = None) -> 'Tensor':
    """Return a copy of this tensor, sharing this tensor's buffer.

    The copy duplicates every field, including those of the backing
    TensorT, except that it references the same Buffer object as the
    original and has no index until added to a subgraph. Assign None
    to the copy's buffer for a tensor with no data.

    Args:
        name: Optional name for the copy. If None, the copy keeps this
              tensor's name.

    Returns:
        A new Tensor duplicating this one.
    """
    # Seed the memo so the deepcopy preserves buffer identity: sharing
    # is by Buffer object, and a duplicate would compile to a duplicate
    # buffer table entry.
    memo = {id(self.buffer): self.buffer}
    duplicate = copy.deepcopy(self, memo)
    duplicate._index = None
    if name is not None:
      duplicate.name = name
    return duplicate

  def equal(self, other: 'Tensor') -> bool:
    """Return True if this tensor equals other, field by field.

    Compare the backing TensorTs recursively, so fields this module
    does not manage still participate, plus quantization and buffer.
    Buffers compare by identity, mirroring how the model expresses
    sharing: tensors referencing distinct but byte-identical Buffers
    compile to distinct buffer table entries and are not equal. The
    tensors' positions in any subgraph do not participate.

    Args:
        other: The tensor to compare against.

    Returns:
        True if the tensors are equal.
    """
    if self.buffer is not other.buffer:
      return False
    if self.quantization != other.quantization:
      return False
    # Exclude the TensorT fields mirrored by the wrapper attributes
    # compared above: buffer, an index assigned at build time, and
    # quantization, which build() syncs from the wrapper attribute.
    # Comparing the raw fields too would misreport tensors of mixed
    # provenance, read versus constructed.
    excluded = ('buffer', 'quantization')
    keys = vars(self._fb).keys() | vars(other._fb).keys()
    return all(
      _fields_equal(getattr(self._fb, k, None), getattr(other._fb, k, None))
      for k in keys
      if k not in excluded
    )

  @property
  def index(self) -> Optional[int]:
    """Tensor index in the subgraph's tensor list.

    Returns index after read() or build(). May be None or stale after
    modifications. Use with caution.
    """
    return self._index

  @property
  def numpy_dtype(self) -> np.dtype:
    """Get numpy dtype corresponding to tensor's TFLite dtype.

    Returns:
        numpy dtype object for use with np.frombuffer, np.array, etc.
    """
    return tensor_type.to_numpy(self.dtype)


class OperatorCode:
  """Operator code specification wrapping an OperatorCodeT flatbuffer object.

  Provides clean APIs for common fields (builtin_code, custom_code, version)
  while preserving all other OperatorCodeT fields during read-modify-write.
  """

  def __init__(
    self,
    builtin_code: tflite.BuiltinOperator = None,
    custom_code: Optional[str] = None,
    version: int = 1,
    _fb: tflite.OperatorCodeT = None,
  ):
    """Initialize OperatorCode.

    Args:
        builtin_code: BuiltinOperator enum value
        custom_code: Custom operator name (for CUSTOM opcode)
        version: Operator version
        _fb: Optional OperatorCodeT for wrapping existing flatbuffer object
    """
    # Use provided OperatorCodeT or create new one
    self._fb = _fb if _fb is not None else tflite.OperatorCodeT()

    # Set fields if provided (these override any values in _fb)
    if builtin_code is not None:
      self.builtin_code = builtin_code
    if custom_code is not None:
      self.custom_code = custom_code
    if version != 1 or _fb is None:
      self.version = version

  @property
  def builtin_code(self) -> tflite.BuiltinOperator:
    """Builtin operator code.

    The schema stores the code in two fields. A converter older than
    schema 3a writes only deprecated_builtin_code and leaves
    builtin_code 0. A newer converter writes both, with
    deprecated_builtin_code limited to
    PLACEHOLDER_FOR_GREATER_OP_CODES. In either case the larger of the
    two fields is the code.
    """
    return max(self._fb.builtinCode, self._fb.deprecatedBuiltinCode)

  @builtin_code.setter
  def builtin_code(self, value: tflite.BuiltinOperator):
    # The schema's comments are unclear about whether a writer fills both
    # fields: they describe each field as the one used for part of the
    # range of codes. Take them to mean both, and limit
    # deprecated_builtin_code to PLACEHOLDER_FOR_GREATER_OP_CODES, the
    # largest value its byte holds. The TFLite converter writes the two
    # fields the same way.
    self._fb.builtinCode = value
    self._fb.deprecatedBuiltinCode = min(
      value, tflite.BuiltinOperator.PLACEHOLDER_FOR_GREATER_OP_CODES
    )

  @property
  def custom_code(self) -> Optional[str]:
    """Custom operator name (for CUSTOM opcode)."""
    c = self._fb.customCode
    if isinstance(c, bytes):
      return c.decode('utf-8')
    return c

  @custom_code.setter
  def custom_code(self, value: Optional[str]):
    self._fb.customCode = value

  @property
  def version(self) -> int:
    """Operator version."""
    return self._fb.version if self._fb.version else 1

  @version.setter
  def version(self, value: int):
    self._fb.version = value


def describe_operators(indices: List[int]) -> str:
  """Names operators by index for a message, e.g. "operators 0, 1, 2".

  More than four operators are summarized by their count.
  """
  if len(indices) == 1:
    return f"operator {indices[0]}"
  if len(indices) <= 4:
    return "operators " + ", ".join(str(i) for i in indices)
  return f"{len(indices)} operators"


_BUILTIN_OPERATOR_NAMES = {
  code: name
  for name, code in vars(tflite.BuiltinOperator).items()
  if not name.startswith("_")
}


def _options_union(options) -> tuple:
  """Return the OperatorT union field and tag for an options object.

  The schema has two options unions. The member's name is the class
  name without its "T" suffix.

  Raises:
      ValueError: If options belongs to neither union.
  """
  name = type(options).__name__
  # Without the suffix check, a read-only class such as Conv2DOptions
  # would match, and fail later in build().
  if name.endswith("T"):
    member = name.removesuffix("T")
    tag = getattr(tflite.BuiltinOptions, member, None)
    if tag is not None:
      return "builtinOptions", tag
    tag = getattr(tflite.BuiltinOptions2, member, None)
    if tag is not None:
      return "builtinOptions2", tag
  raise ValueError(f"{name} is not a member of either builtin options union")


class Operator:
  """Operator specification wrapping an OperatorT flatbuffer object.

  Provides clean APIs for common fields (opcode, inputs, outputs,
  custom_code, options) while preserving all other OperatorT fields
  (custom_options, intermediates, mutating_variable_inputs, etc.)
  during read-modify-write.
  """

  def __init__(
    self,
    opcode: Union[tflite.BuiltinOperator, int] = None,
    inputs: List[Optional[Tensor]] = None,
    outputs: List[Tensor] = None,
    options=None,
    custom_code: Optional[str] = None,
    opcode_index: Optional[int] = None,
    _fb: tflite.OperatorT = None,
  ):
    """Initialize Operator.

    Args:
        opcode: BuiltinOperator enum value or CUSTOM
        inputs: List of input Tensor objects, None for an absent input
        outputs: List of output Tensor objects
        options: Builtin options object, e.g. tflite.Conv2DOptionsT
        custom_code: Custom operator name (for CUSTOM opcode)
        opcode_index: Index into operator_codes (set during read)
        _fb: Optional OperatorT for wrapping existing flatbuffer object
    """
    # Use provided OperatorT or create new one
    self._fb = _fb if _fb is not None else tflite.OperatorT()
    self._index = None

    # Tensor lists (managed separately; _fb stores indices, not objects)
    self.inputs = inputs if inputs is not None else []
    self.outputs = outputs if outputs is not None else []

    # These are derived from OperatorCode, not stored in OperatorT directly
    self._opcode = opcode
    self._custom_code = custom_code
    self._opcode_index = opcode_index

    # Overrides any options in _fb
    if options is not None:
      self.options = options

  @property
  def opcode(self) -> Union[tflite.BuiltinOperator, int]:
    """Builtin operator code."""
    return self._opcode

  @opcode.setter
  def opcode(self, value: Union[tflite.BuiltinOperator, int]):
    self._opcode = value

  @property
  def custom_code(self) -> Optional[str]:
    """Custom operator name (for CUSTOM opcode)."""
    return self._custom_code

  @custom_code.setter
  def custom_code(self, value: Optional[str]):
    self._custom_code = value

  @property
  def opcode_name(self) -> str:
    """The operator's kind as text, for display.

    Custom operators go by their custom code, builtins by the name of
    their enumerator, and an unrecognized code by its number.
    """
    if self._custom_code is not None:
      return self._custom_code
    return _BUILTIN_OPERATOR_NAMES.get(self._opcode, f"opcode {self._opcode}")

  @property
  def options(self):
    """Builtin options object, or None.

    Set it in the constructor or by assignment:

        Operator(
          opcode=tflite.BuiltinOperator.CONV_2D,
          inputs=[activation, filter, bias],
          outputs=[output],
          options=tflite.Conv2DOptionsT(strideW=1, strideH=1),
        )

    Edits to the returned object change the operator.
    """
    if self._fb.builtinOptions is not None:
      return self._fb.builtinOptions
    return self._fb.builtinOptions2

  @options.setter
  def options(self, value):
    """Set builtin options and the matching union tag.

    Clears both unions first. Assign None to remove options.

    Raises:
        ValueError: If value belongs to neither options union.
    """
    self._fb.builtinOptions = None
    self._fb.builtinOptionsType = 0
    self._fb.builtinOptions2 = None
    self._fb.builtinOptions2Type = 0
    if value is not None:
      field, tag = _options_union(value)
      setattr(self._fb, field, value)
      setattr(self._fb, field + "Type", tag)

  @property
  def opcode_index(self) -> Optional[int]:
    """Index into operator_codes array (from read or after build)."""
    return self._opcode_index

  @opcode_index.setter
  def opcode_index(self, value: Optional[int]):
    self._opcode_index = value

  @property
  def index(self) -> Optional[int]:
    """Operator index in the subgraph's operator list.

    Returns index after read() or build(). May be None or stale after
    modifications. Use with caution.
    """
    return self._index


class Subgraph:
  """Subgraph specification wrapping a SubGraphT flatbuffer object.

  Provides clean APIs for common fields (tensors, operators, inputs, outputs,
  name) while preserving all other SubGraphT fields during read-modify-write.
  """

  def __init__(
    self,
    tensors: List[Tensor] = None,
    operators: List[Operator] = None,
    inputs: List[Tensor] = None,
    outputs: List[Tensor] = None,
    name: Optional[str] = None,
    _fb: tflite.SubGraphT = None,
  ):
    """Initialize Subgraph.

    Args:
        tensors: List of Tensor objects
        operators: List of Operator objects
        inputs: List of input Tensor objects
        outputs: List of output Tensor objects
        name: Subgraph name for debugging
        _fb: Optional SubGraphT for wrapping existing flatbuffer object
    """
    # Use provided SubGraphT or create new one
    self._fb = _fb if _fb is not None else tflite.SubGraphT()
    self._index = None

    # Lists of objects (managed separately; _fb stores indices/arrays)
    self.tensors = tensors if tensors is not None else []
    self.operators = operators if operators is not None else []
    self.inputs = inputs if inputs is not None else []
    self.outputs = outputs if outputs is not None else []

    # Set name if provided (overrides _fb value)
    if name is not None:
      self.name = name

  @property
  def name(self) -> Optional[str]:
    """Subgraph name for debugging."""
    n = self._fb.name
    if isinstance(n, bytes):
      return n.decode('utf-8')
    return n

  @name.setter
  def name(self, value: Optional[str]):
    self._fb.name = value

  def add_tensor(self, **kwargs) -> Tensor:
    """Add tensor imperatively and return it."""
    t = Tensor(**kwargs)
    t._index = len(self.tensors)
    self.tensors.append(t)
    return t

  def add_operator(self, **kwargs) -> Operator:
    """Add operator imperatively and return it."""
    op = Operator(**kwargs)
    op._index = len(self.operators)
    self.operators.append(op)
    return op

  def tensor_by_name(self, name: str) -> Tensor:
    """Look up a tensor by name.

    Args:
      name: The tensor name to find.

    Returns:
      The Tensor with the given name.

    Raises:
      KeyError: If no tensor with that name exists.
    """
    for t in self.tensors:
      if t.name == name:
        return t
    raise KeyError(f"No tensor named {name!r}")

  def consumers_of(self, tensor: Tensor) -> List[Operator]:
    """Find the operators in this subgraph that read a tensor.

    Args:
      tensor: The tensor whose consumers to find.

    Returns:
      The operators, in subgraph order, with tensor among their inputs.
    """
    return [op for op in self.operators if tensor in op.inputs]

  @property
  def index(self) -> Optional[int]:
    """Subgraph index in the model's subgraph list.

    Returns index after read() or build(). May be None or stale after
    modifications. Use with caution.
    """
    return self._index


class Model:
  """Model specification wrapping a ModelT flatbuffer object.

  Provides clean APIs for common fields (subgraphs, buffers, operator_codes,
  metadata, description) while preserving all other ModelT fields during
  read-modify-write.
  """

  def __init__(
    self,
    subgraphs: List[Subgraph] = None,
    buffers: _BufferList = None,
    operator_codes: List[OperatorCode] = None,
    metadata: dict = None,
    description: Optional[str] = None,
    _fb: tflite.ModelT = None,
  ):
    """Initialize Model.

    Args:
        subgraphs: List of Subgraph objects
        buffers: BufferList for tensor data
        operator_codes: List of OperatorCode objects
        metadata: Dict of metadata name -> bytes
        description: Model description string
        _fb: Optional ModelT for wrapping existing flatbuffer object
    """
    # Use provided ModelT or create new one
    self._fb = _fb if _fb is not None else tflite.ModelT()

    # Lists of objects (managed separately; _fb stores arrays)
    self.subgraphs = subgraphs if subgraphs is not None else []
    self.buffers = buffers if buffers is not None else _BufferList()
    self.operator_codes = operator_codes if operator_codes is not None else []
    self.metadata = metadata if metadata is not None else {}
    # The buffer each metadata value was read from, by name
    self._metadata_buffers = {}

    # Set description if provided (overrides _fb value)
    if description is not None:
      self.description = description

  @property
  def description(self) -> Optional[str]:
    """Model description string."""
    d = self._fb.description
    if isinstance(d, bytes):
      return d.decode('utf-8')
    return d

  @description.setter
  def description(self, value: Optional[str]):
    self._fb.description = value

  def add_subgraph(self, **kwargs) -> Subgraph:
    """Add subgraph imperatively and return it."""
    sg = Subgraph(**kwargs)
    sg._index = len(self.subgraphs)
    self.subgraphs.append(sg)
    return sg

  def build(self) -> bytearray:
    """Compile to flatbuffer with automatic bookkeeping."""
    compiler = _ModelCompiler(self)
    return compiler.compile()


def iter_tensors(model: Model):
  """Yield every tensor in the model exactly once.

  Walk the same sources the compiler collects from: each subgraph's
  tensor list, inputs, outputs, and the tensors inline on operators.
  Skip the None marking an absent optional operator input, so callers
  can dereference every yielded value as a tensor.

  Args:
      model: The model whose tensors to yield.

  Yields:
      Each distinct Tensor in the model.
  """
  seen = set()
  for sg in model.subgraphs:
    sources = [sg.tensors, sg.inputs, sg.outputs]
    sources.extend(op.inputs for op in sg.operators)
    sources.extend(op.outputs for op in sg.operators)
    for source in sources:
      for tensor in source:
        if tensor is None:
          continue
        if id(tensor) not in seen:
          seen.add(id(tensor))
          yield tensor


def dedupe_buffers(model: Model) -> None:
  """Merge byte-identical buffers into one shared Buffer.

  Repoint tensors whose buffers hold equal contents at a single
  canonical Buffer object, the first encountered, mirroring the TfLite
  converter's deduplication of identical constants. Leave tensors
  marked is_variable alone: mutable data must not alias. Merged-away
  buffers linger in model.buffers until pruned.

  Args:
      model: The model to modify in place.
  """
  canonical: dict[bytes, Buffer] = {}
  for tensor in iter_tensors(model):
    if tensor.buffer is None or tensor.is_variable:
      continue
    existing = canonical.get(tensor.buffer.data)
    if existing is None:
      canonical[tensor.buffer.data] = tensor.buffer
    else:
      tensor.buffer = existing


def prune_buffers(model: Model) -> None:
  """Drop buffers that no tensor references from model.buffers.

  Rebuild the buffer list with only the conventional empty buffer 0
  and the buffers some tensor references, renumbering indices. A model
  built from scratch keeps an empty buffer list and the compiler emits
  only referenced buffers, so pruning matters for models from read(),
  whose buffer list the compiler preserves wholesale.

  Args:
      model: The model to modify in place.
  """
  if not model.buffers:
    return
  referenced = {
    id(tensor.buffer)
    for tensor in iter_tensors(model)
    if tensor.buffer is not None
  }
  survivors = _BufferList()
  survivors.append(model.buffers[0])
  for buffer in model.buffers[1:]:
    if id(buffer) in referenced:
      survivors.append(buffer)
  model.buffers = survivors


def read(buffer: bytes) -> Model:
  """Read a TFLite flatbuffer and return a Model object."""
  fb_model = tflite.ModelT.InitFromPackedBuf(buffer, 0)

  # Create Model wrapping the ModelT; all fields preserved in _fb
  model = Model(_fb=fb_model)

  # An absent vector reads as None. Treat it as empty, as other readers
  # do: the C++ object API leaves out empty vectors when it packs.

  # Create all buffers first (so tensors can reference them)
  for i, fb_buf in enumerate(fb_model.buffers or []):
    buf_data = bytes(fb_buf.data) if fb_buf.data is not None else b''
    buf = Buffer(data=buf_data, index=i)
    model.buffers.append(buf)

  # Read operator codes
  for fb_opcode in fb_model.operatorCodes or []:
    # Create OperatorCode wrapping the OperatorCodeT; all fields preserved in _fb
    opcode = OperatorCode(_fb=fb_opcode)
    model.operator_codes.append(opcode)

  # Read subgraphs
  for sg_idx, fb_sg in enumerate(fb_model.subgraphs or []):
    # Create Subgraph wrapping the SubGraphT; all fields preserved in _fb
    sg = Subgraph(_fb=fb_sg)
    sg._index = sg_idx

    # Read tensors
    for tensor_idx, fb_tensor in enumerate(fb_sg.tensors or []):
      # Resolve buffer reference
      # Buffer 0 is the empty buffer (TFLite convention), so treat it as None
      buf = None if fb_tensor.buffer == 0 else model.buffers[fb_tensor.buffer]

      # Read quantization parameters if present
      quant = None
      if fb_tensor.quantization:
        fb_quant = fb_tensor.quantization
        if fb_quant.scale is not None and len(fb_quant.scale) > 0:
          scales = list(fb_quant.scale)
          # Copy zero_points as-is, don't expand (per review feedback)
          zeros = (
            list(fb_quant.zeroPoint) if fb_quant.zeroPoint is not None else [0]
          )
          # Copy axis if: (1) it's non-zero, or (2) there are multiple scales.
          # This preserves per-channel quant with 1 channel (axis non-zero, 1 scale)
          # while treating default axis=0 with 1 scale as per-tensor (axis=None).
          axis = fb_quant.quantizedDimension
          if axis == 0 and len(scales) == 1:
            axis = None
          quant = Quantization(scales=scales, zero_points=zeros, axis=axis)

      # Create Tensor wrapping the TensorT; all fields preserved in _fb
      tensor = Tensor(_fb=fb_tensor, buffer=buf, quantization=quant)
      tensor._index = tensor_idx

      sg.tensors.append(tensor)

    # Read operators
    for op_idx, fb_op in enumerate(fb_sg.operators or []):
      # Get operator code info
      opcode_obj = model.operator_codes[fb_op.opcodeIndex]

      # Resolve tensor indices to Tensor objects
      inputs = []
      for i in fb_op.inputs if fb_op.inputs is not None else []:
        if i == -1:
          # The schema marks an absent optional input with an index of -1.
          inputs.append(None)
        elif i < 0:
          raise ValueError(f"invalid operator input index {i}.")
        else:
          inputs.append(sg.tensors[i])
      outputs = _resolve_tensors(sg.tensors, fb_op.outputs)

      # Create Operator wrapping the OperatorT; all fields preserved in _fb
      op = Operator(
        _fb=fb_op,
        opcode=opcode_obj.builtin_code,
        inputs=inputs,
        outputs=outputs,
        custom_code=opcode_obj.custom_code,
        opcode_index=fb_op.opcodeIndex,
      )
      op._index = op_idx
      sg.operators.append(op)

    # Read subgraph inputs/outputs
    sg.inputs = _resolve_tensors(sg.tensors, fb_sg.inputs)
    sg.outputs = _resolve_tensors(sg.tensors, fb_sg.outputs)

    model.subgraphs.append(sg)

  # Read metadata
  if fb_model.metadata:
    for entry in fb_model.metadata:
      # Decode metadata name
      name = entry.name
      if isinstance(name, bytes):
        name = name.decode('utf-8')

      # Get metadata value from buffer
      buffer = fb_model.buffers[entry.buffer]
      value = bytes(buffer.data) if buffer.data is not None else b''

      model.metadata[name] = value
      model._metadata_buffers[name] = model.buffers[entry.buffer]

  return model


def _resolve_tensors(tensors: List[Tensor], indices) -> List[Tensor]:
  """Resolve tensor indices, rejecting negative ones.

  Args:
      tensors: The subgraph's tensors.
      indices: The indices to resolve, or None for none at all.

  Returns:
      The tensors the indices name.

  Raises:
      ValueError: If an index is negative.
  """
  resolved = []
  for i in indices if indices is not None else []:
    if i < 0:
      raise ValueError(f"invalid tensor index {i}.")
    resolved.append(tensors[i])
  return resolved


class _AlignedBufferT(tflite.BufferT):
  """Internal: a BufferT that packs its data at the schema's alignment.

  The Python code flatc generates ignores force_align, and starts the
  data vector with an alignment of 1. This Pack() starts it with
  _BUFFER_DATA_ALIGNMENT instead.
  """

  def __init__(self, data: bytes):
    super().__init__()
    self.data = bytes(data)

  def Pack(self, builder):
    # Leave out empty data, as the C++ object API does.
    data = None
    if self.data:
      n = len(self.data)
      builder.StartVector(1, n, _BUFFER_DATA_ALIGNMENT)
      # Copy the data in one slice, as Builder.CreateByteVector() does,
      # rather than one byte at a time as the generated Pack() does.
      builder.head = builder.Head() - n
      builder.Bytes[builder.Head() : builder.Head() + n] = self.data
      data = builder.EndVector()
    tflite.BufferStart(builder)
    if data is not None:
      tflite.BufferAddData(builder, data)
    tflite.BufferAddOffset(builder, self.offset)
    tflite.BufferAddSize(builder, self.size)
    return tflite.BufferEnd(builder)


def _without_empty_vectors(obj):
  """Internal: returns a copy of an object API tree without empty fields.

  The generated Pack() writes empty vectors and strings. The schema lets
  them be absent, and the C++ object API omits them. Copy rather than
  change obj, which the editor's objects still use.
  """
  copied = copy.copy(obj)
  for name, value in list(vars(copied).items()):
    if isinstance(value, (list, np.ndarray, str, bytes)):
      if len(value) == 0:
        setattr(copied, name, None)
      elif isinstance(value, list) and hasattr(value[0], "Pack"):
        setattr(copied, name, [_without_empty_vectors(v) for v in value])
    elif hasattr(value, "Pack"):
      setattr(copied, name, _without_empty_vectors(value))
  return copied


class _ModelCompiler:
  """Internal: compiles Model to flatbuffer with automatic bookkeeping."""

  def __init__(self, model: Model):
    self.model = model
    self._buffers = []
    self._buffer_map = {}  # Map Buffer object id to index
    self._operator_codes = {}

  def compile(self) -> bytearray:
    """Compile model using backing ModelT, preserving all fields."""
    # Use the backing ModelT directly---this preserves all fields we don't
    # explicitly handle (signature_defs, etc.)
    root = self.model._fb

    # A .tflite file declares schema version 3. A model built from
    # scratch leaves the field at the flatbuffer default of 0; a model
    # from read() keeps the version it declared.
    if not root.version:
      root.version = 3

    # Initialize buffers
    # If model.buffers exists (from read()), preserve those buffers
    if self.model.buffers:
      for buf in self.model.buffers:
        self._buffers.append(_AlignedBufferT(buf.data))
        self._buffer_map[id(buf)] = buf.index
    else:
      # Creating model from scratch: initialize buffer 0 as empty (TFLite convention)
      self._buffers = [_AlignedBufferT(b"")]
      # Note: buffer 0 should not be in _buffer_map since tensors without data use it

    # Auto-collect and register operator codes
    self._collect_operator_codes()
    root.operatorCodes = list(self._operator_codes.values())

    # Process subgraphs
    root.subgraphs = []
    for sg in self.model.subgraphs:
      root.subgraphs.append(self._compile_subgraph(sg))

    # Process buffers
    root.buffers = self._buffers

    # Process metadata
    root.metadata = self._compile_metadata()

    # Pack and return
    builder = flatbuffers.Builder(4 * 2**20)
    packed = _without_empty_vectors(root).Pack(builder)
    builder.Finish(packed, file_identifier=_TFLITE_FILE_IDENTIFIER)
    return builder.Output()

  def _collect_operator_codes(self):
    """Scan all operators and build operator code table."""
    # Build lookup from existing OperatorCodes (from read()) to reuse their _fb
    existing_opcodes = {
      (oc.builtin_code, oc.custom_code): oc for oc in self.model.operator_codes
    }

    for sg in self.model.subgraphs:
      for op in sg.operators:
        key = (op.opcode, op.custom_code)
        if key not in self._operator_codes:
          if key in existing_opcodes:
            self._operator_codes[key] = existing_opcodes[key]._fb
          else:
            opcode = OperatorCode(builtin_code=op.opcode)
            if op.custom_code:
              opcode.custom_code = op.custom_code
            self._operator_codes[key] = opcode._fb

  def _compile_subgraph(self, sg: Subgraph) -> tflite.SubGraphT:
    """Compile subgraph using backing SubGraphT, preserving all fields."""
    # Use the backing SubGraphT directly---this preserves all fields we don't
    # explicitly handle (debug_metadata_index, etc.)
    sg_t = sg._fb

    # Collect all tensors (from tensor list and inline in operators)
    all_tensors = list(sg.tensors)
    tensor_to_index = {}
    for i, t in enumerate(all_tensors):
      t._index = i
      tensor_to_index[id(t)] = i

    # Extract inline tensors from operators and subgraph inputs/outputs
    inline_sources = [op.inputs + op.outputs for op in sg.operators]
    inline_sources.append(sg.inputs)
    inline_sources.append(sg.outputs)
    for source in inline_sources:
      for tensor in source:
        if tensor is None:
          continue
        if id(tensor) not in tensor_to_index:
          tensor._index = len(all_tensors)
          tensor_to_index[id(tensor)] = tensor._index
          all_tensors.append(tensor)

    # Compile all tensors
    sg_t.tensors = []
    for tensor in all_tensors:
      sg_t.tensors.append(self._compile_tensor(tensor))

    # Compile operators
    sg_t.operators = []
    for op_idx, op in enumerate(sg.operators):
      op._index = op_idx
      sg_t.operators.append(self._compile_operator(op, tensor_to_index))

    # Set subgraph inputs/outputs
    sg_t.inputs = [tensor_to_index[id(t)] for t in sg.inputs]
    sg_t.outputs = [tensor_to_index[id(t)] for t in sg.outputs]

    return sg_t

  def _compile_operator(
    self, op: Operator, tensor_to_index: dict
  ) -> tflite.OperatorT:
    """Compile operator using backing OperatorT, preserving all fields."""
    # Use the backing OperatorT directly---this preserves all fields we don't
    # explicitly handle (builtin_options, custom_options, intermediates, etc.)
    op_t = op._fb

    # Get opcode index
    key = (op.opcode, op.custom_code)
    opcode_index = list(self._operator_codes.keys()).index(key)
    op_t.opcodeIndex = opcode_index

    # Resolve tensor references to indices
    op_t.inputs = [
      -1 if inp is None else tensor_to_index[id(inp)] for inp in op.inputs
    ]
    op_t.outputs = [tensor_to_index[id(outp)] for outp in op.outputs]

    return op_t

  def _compile_tensor(self, tensor: Tensor) -> tflite.TensorT:
    """Compile tensor using backing TensorT, preserving all fields."""
    # Use the backing TensorT directly---this preserves all fields we don't
    # explicitly handle (is_variable, sparsity, shape_signature, has_rank, etc.)
    t = tensor._fb

    # Handle buffer assignment
    if tensor.buffer is None:
      # No data: use buffer 0
      t.buffer = 0
    else:
      # Has buffer: get or create index for it
      buf_id = id(tensor.buffer)
      if buf_id not in self._buffer_map:
        # First time seeing this buffer, add it
        self._buffers.append(_AlignedBufferT(tensor.buffer.data))
        buf_index = len(self._buffers) - 1
        self._buffer_map[buf_id] = buf_index
        tensor.buffer.index = buf_index
      t.buffer = self._buffer_map[buf_id]

    # Sync quantization: merge our Quantization object into _fb.quantization
    if tensor.quantization:
      if t.quantization is None:
        t.quantization = tflite.QuantizationParametersT()
      # Update only the fields we manage; other fields (min, max, details)
      # are preserved from the original _fb.quantization
      q = tensor.quantization
      scales = [q.scales] if isinstance(q.scales, (int, float)) else q.scales
      zeros = (
        [q.zero_points] if isinstance(q.zero_points, int) else q.zero_points
      )
      t.quantization.scale = scales
      t.quantization.zeroPoint = zeros
      if q.axis is not None:
        t.quantization.quantizedDimension = q.axis

    return t

  def _compile_metadata(self):
    """Compile metadata, creating buffers for metadata values."""
    # Write a value back to the buffer it was read from, rather than
    # leave a stale copy there, and empty the buffer of a deleted name.
    read_from = {
      name: self._buffer_map[id(buf)]
      for name, buf in self.model._metadata_buffers.items()
      if id(buf) in self._buffer_map
    }
    owners = collections.Counter(read_from.values())
    read_from = {n: i for n, i in read_from.items() if owners[i] == 1}
    for name, index in read_from.items():
      if name not in self.model.metadata:
        self._buffers[index] = _AlignedBufferT(b"")

    if not self.model.metadata:
      return []

    metadata_entries = []
    for name, value in self.model.metadata.items():
      if name in read_from:
        buf_index = read_from[name]
        self._buffers[buf_index] = _AlignedBufferT(value)
      else:
        self._buffers.append(_AlignedBufferT(value))
        buf_index = len(self._buffers) - 1

      # Create metadata entry
      entry = tflite.MetadataT()
      entry.name = name
      entry.buffer = buf_index
      metadata_entries.append(entry)

    return metadata_entries
