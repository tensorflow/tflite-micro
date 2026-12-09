# Copyright 2024 The TensorFlow Authors. All Rights Reserved.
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
r"""
*** EXPERIMENTAL ***
This is an experimental tool and is subject to change at any time

This tool will allow reordering of the command line specified operators.
The reordered operators will be moved within their subgraph, such that they
are more closely colocated to another operator which consumes their output
tensor.

The output model will be properly aligned as per the .tflite flatbuffer schema.

Usage:
  bazel run tensorflow/lite/micro/tools:reorder_ops -- \
      --input=<input.tflite> \
      --output=<output.tflite> \
      --ops=<operator_name[,operator_name]...> \
      [--arena_size=<bytes>]

Run this way, the tool also runs inference on the model in the TFLM Python
interpreter, before and after reordering, giving both runs the same random
input data, drawn with seed 42. For each run it prints the tensor arena
allocations and a CRC32 of the output data, and it warns if the CRCs
differ. The interpreter's tensor arena is --arena_size bytes, or 10 times
the model size by default.

The module can also be imported. Its public API is reorder(), which works
on a .tflite flatbuffer, and reorder_model(), which works on a model read
with model_editor.

How it works:
  The operators of a subgraph are walked in their original order and
  appended to a new operator list. An operator of a kind named for
  reordering, with at least one output, is not appended when it is reached.
  Instead it is held as "pending", keyed by each of its output tensors.
  When a later operator reads any of those tensors, the pending operator is
  appended just before it, so an operator with several outputs is placed
  before the first reader of any of them. Pending operators can feed other
  pending operators, and those are appended first in turn. Pending
  operators left at the end of the subgraph are appended last.

  Naming CUSTOM moves every custom operator, such as DECODE. IF, WHILE,
  CALL_ONCE and ASSIGN_VARIABLE cannot be named: they may assign variables,
  so they are never moved.

State:
  Moving an operator later is only safe if no operator it moves past
  writes what it reads, or reads or writes what it writes. Tensors carry
  most data, and are handled above. Two other kinds of state are tracked:

  Resource variables, which READ_VARIABLE reads and ASSIGN_VARIABLE writes.
  A CALL_ONCE, IF or WHILE writes the resource variables that the
  subgraphs it calls write. Called subgraphs are processed, once each, when
  the operator calling them is reached, to learn which they write.

  Variable tensors, marked is_variable, which hold state such as that of
  SVDF and LSTM. An operator using one is taken to both read and write it
  in place. Tensors are unique to each subgraph, and IF and WHILE copy
  tensors to and from the subgraphs they call, so each variable tensor is
  state of its own subgraph.

  When an operator is reached, the pending operators it would conflict
  with are placed before it, in their original order. Custom operators,
  such as DECODE, are taken to be benign: they are assumed to use no
  resource variables and call no subgraphs.

  In a valid model a resource variable is assigned before it is first
  read: by an ASSIGN_VARIABLE earlier in the same subgraph, or in the init
  subgraph of a CALL_ONCE that comes before the read. Operators only ever
  move later, so a READ_VARIABLE never moves ahead of the assignment that
  initializes its variable. Only later assignments, which update the
  variable, can hold a read back.

Resource variables:
  A resource variable is identified by the container and shared name of
  the VAR_HANDLE operators that create its resource tensors, so VAR_HANDLE
  operators in different subgraphs can refer to the same variable. As in
  the TFLM runtime, a missing name is the same as an empty one.

  Before any reordering, every resource tensor is matched to a variable by
  following the copies TFLM makes for IF and WHILE: from an IF's inputs to
  its branches' inputs, and from the branch outputs back to the IF's
  outputs; from a WHILE's inputs to its outputs and its cond inputs, and
  from its outputs to the body and cond inputs and back from the body
  outputs. A resource tensor that receives copies of more than one
  variable, or of a resource tensor of any other origin, refers to an
  unknown variable. That is handled cautiously: a read of an unknown
  variable is held back by any assignment, and an assignment to an unknown
  variable holds back every read.

Limits:
  Only subgraph 0 and the subgraphs its operators call, directly or not,
  are reordered.

  A model with an offline memory plan, in OfflineMemoryAllocation
  metadata, is rejected: the plan lets tensors share memory based on when
  they are alive in the original operator order, and reordering changes
  that.

Memory:
  Moving an operator later keeps its input tensors alive longer. When those
  inputs are constants, as for DEQUANTIZE and DECODE, this costs nothing,
  and the moved operator's outputs are alive for less time. When an input
  is an activation, as for RELU or ADD, moving the operator can raise the
  peak memory TFLM plans for its tensor arena.
"""

import argparse
import difflib
import zlib
from pathlib import Path
from typing import (
  Dict,
  FrozenSet,
  Iterable,
  Iterator,
  List,
  Optional,
  Set,
  Tuple,
  Type,
  TypeVar,
  Union,
)

import numpy as np

from tflite_micro.tensorflow.lite.micro.python import (
  schema_py_generated as tflite,
)
from tflite_micro.tensorflow.lite.micro.tools import model_editor

_Op = tflite.BuiltinOperator

# A small integer naming one resource variable, assigned in the order
# VAR_HANDLE operators are found, subgraph by subgraph.
_VarId = int

# Stands for a resource variable that is not known. A read of it may read
# any resource variable, and an assignment to it may assign any.
_ANY_VAR: _VarId = -1

# What an operator reads or writes besides tensors: resource variables, as
# _VarIds, and variable tensors, as the Tensors themselves.
_StateKey = Union[_VarId, model_editor.Tensor]
_State = Set[_StateKey]

_SubgraphIndex = int

# A builtin options class, such as tflite.IfOptionsT.
_OptionsT = TypeVar('_OptionsT')

# The metadata of an offline memory plan, as TFLM names it.
_OFFLINE_PLAN_METADATA = 'OfflineMemoryAllocation'

# Operators that may assign variables. _process_operator() never holds
# them back, so naming one would do nothing.
_NEVER_MOVED = frozenset(
  [
    _Op.ASSIGN_VARIABLE,
    _Op.CALL_ONCE,
    _Op.IF,
    _Op.WHILE,
  ]
)


def _variable_name(value: Union[str, bytes, None]) -> bytes:
  """Normalize a VAR_HANDLE container or shared name.

  A name read from a model is bytes, one set in Python may be str, and an
  absent name is None. TFLM treats an absent name as an empty one.
  """
  if value is None:
    return b''
  if isinstance(value, str):
    return value.encode('utf-8')
  return bytes(value)


def _is_resource(tensor: Optional[model_editor.Tensor]) -> bool:
  return tensor is not None and tensor.dtype == tflite.TensorType.RESOURCE


def _overlap(a: _State, b: _State) -> bool:
  """Return whether two sets of state may share an element.

  _ANY_VAR may be any resource variable, so it overlaps any resource
  variable, but not a variable tensor.
  """
  if a & b:
    return True
  if _ANY_VAR in a and any(isinstance(key, int) for key in b):
    return True
  if _ANY_VAR in b and any(isinstance(key, int) for key in a):
    return True
  return False


class _Access:
  """The state an operator reads and writes, besides its tensors."""

  def __init__(self, reads: _State, writes: _State) -> None:
    self.reads = reads
    self.writes = writes

  def __bool__(self) -> bool:
    return bool(self.reads or self.writes)

  def conflicts(self, other: '_Access') -> bool:
    """Return whether the order of two operators with these accesses matters.

    It matters when either writes what the other reads or writes.
    """
    return _overlap(self.writes, other.reads | other.writes) or _overlap(
      other.writes, self.reads | self.writes
    )

  def resource_writes(self) -> Set[_VarId]:
    """Return the resource variables written, the part a caller sees."""
    return {key for key in self.writes if isinstance(key, int)}


class _Context:
  """The state of one reordering pass over a model.

  The context holds the reordered operator list of each subgraph, the
  pending operators which may still be relocated, and the variable each
  resource tensor refers to.

  Operators and tensors are keyed by object identity. Tensors are unique
  to each subgraph, so a tensor also identifies its subgraph.
  """

  def __init__(
    self, model: model_editor.Model, ops: FrozenSet[int], debug: bool = False
  ) -> None:
    """Initialize the context, and match resource tensors to variables.

    Args:
      model: The model to reorder. Its subgraphs are changed in place.
      ops: The BuiltinOperator values of the operators to reorder.
      debug: Whether to print each subgraph as it is reordered.

    Raises:
      ValueError: If a tensor has more than one producer in a subgraph, or
        a VAR_HANDLE, IF or WHILE operator lacks its options.
    """
    self.model = model
    self.debug = debug
    self._ops_to_reorder = ops
    num_subgraphs = len(model.subgraphs)
    # The new operator list of each subgraph, built up in order.
    self._reordered: List[List[model_editor.Operator]] = [
      [] for _ in range(num_subgraphs)
    ]
    # For counting moved operators: the highest original position placed
    # so far in each subgraph, and how many operators were placed after an
    # operator that originally came after them.
    self._max_placed: List[int] = [-1] * num_subgraphs
    self._moved: List[int] = [0] * num_subgraphs
    # Subgraphs being processed, to catch a subgraph that calls itself.
    self._in_progress: Set[_SubgraphIndex] = set()
    # The resource variables each processed subgraph writes, including
    # through the subgraphs it calls, by subgraph index.
    self._writes: Dict[_SubgraphIndex, Set[_VarId]] = {}
    # { output_tensor : pending operator } of each subgraph. Dicts keep
    # insertion order, so this is also the order operators were held.
    self._pending: List[Dict[model_editor.Tensor, model_editor.Operator]] = [
      {} for _ in range(num_subgraphs)
    ]
    # The pending operators that access state, with their accesses, in the
    # order they were held. Kept apart so that checking for conflicts
    # scans only these.
    self._pending_access: List[Dict[model_editor.Operator, _Access]] = [
      {} for _ in range(num_subgraphs)
    ]
    # Operators don't know their subgraph or original position, so record
    # them for each.
    self._subgraph_of_op: Dict[model_editor.Operator, _SubgraphIndex] = {}
    self._position_of_op: Dict[model_editor.Operator, int] = {}
    for subgraph_index, subgraph in enumerate(model.subgraphs):
      produced: Set[model_editor.Tensor] = set()
      for position, op in enumerate(subgraph.operators):
        self._subgraph_of_op[op] = subgraph_index
        self._position_of_op[op] = position
        for tensor in op.outputs:
          if tensor in produced:
            raise ValueError(
              f'tensor {tensor.name!r} has more than one '
              f'producer in subgraph {subgraph_index}'
            )
          produced.add(tensor)
    # The (container, shared_name) of each resource variable, by _VarId.
    self._var_names: List[Tuple[bytes, bytes]] = []
    self._var_of_tensor = self._resolve_variables()

  def describe(self, op: model_editor.Operator) -> str:
    """Name an operator in a message, by its original position."""
    return (
      f'{op.opcode_name} operator #{self._position_of_op[op]} '
      f'of subgraph {self.subgraph_index(op)}'
    )

  def subgraph_index(self, op: model_editor.Operator) -> _SubgraphIndex:
    """Return the index of the subgraph an operator belongs to."""
    return self._subgraph_of_op[op]

  def options(
    self, op: model_editor.Operator, options_type: Type[_OptionsT]
  ) -> _OptionsT:
    """Return an operator's builtin options, checking their type.

    Raises:
      ValueError: If the operator lacks options of that type.
    """
    options = op.options
    if not isinstance(options, options_type):
      raise ValueError(
        f'{self.describe(op)} has no {options_type.__name__[:-1]}'
      )
    return options

  # Resource variables

  def _resolve_variables(self) -> Dict[model_editor.Tensor, _VarId]:
    """Match each resource tensor of the model to the variable it refers to.

    VAR_HANDLE outputs refer to the variable they name. Other resource
    tensors get their variable from the tensors TFLM copies into them for
    IF and WHILE, found by repeating until nothing changes. A tensor that
    receives more than one variable, or receives none, refers to
    _ANY_VAR.

    Returns:
      { resource_tensor : variable }
    """
    var_ids: Dict[Tuple[bytes, bytes], _VarId] = {}
    resolved: Dict[model_editor.Tensor, _VarId] = {}
    # (source, destination) of each tensor copy IF and WHILE make.
    copies: List[Tuple[Optional[model_editor.Tensor], model_editor.Tensor]] = []
    subgraphs = self.model.subgraphs
    for subgraph in subgraphs:
      for op in subgraph.operators:
        if op.opcode == _Op.VAR_HANDLE:
          options = self.options(op, tflite.VarHandleOptionsT)
          key = (
            _variable_name(options.container),
            _variable_name(options.sharedName),
          )
          if key not in var_ids:
            var_ids[key] = len(self._var_names)
            self._var_names.append(key)
          for tensor in op.outputs:
            resolved[tensor] = var_ids[key]
        elif op.opcode == _Op.IF:
          options = self.options(op, tflite.IfOptionsT)
          for index in (options.thenSubgraphIndex, options.elseSubgraphIndex):
            branch = subgraphs[index]
            # inputs[0] is the condition; the rest go to the branch.
            copies += zip(op.inputs[1:], branch.inputs)
            copies += zip(branch.outputs, op.outputs)
        elif op.opcode == _Op.WHILE:
          options = self.options(op, tflite.WhileOptionsT)
          cond = subgraphs[options.condSubgraphIndex]
          body = subgraphs[options.bodySubgraphIndex]
          copies += zip(op.inputs, cond.inputs)
          copies += zip(op.inputs, op.outputs)
          copies += zip(op.outputs, body.inputs)
          copies += zip(body.outputs, op.outputs)
          copies += zip(op.outputs, cond.inputs)
    resource_copies: List[Tuple[model_editor.Tensor, model_editor.Tensor]] = [
      (source, destination)
      for source, destination in copies
      if source is not None and _is_resource(source)
    ]

    # A resource tensor neither a VAR_HANDLE creates nor a copy fills, such
    # as an input of subgraph 0, refers to an unknown variable.
    destinations = {destination for _, destination in resource_copies}
    for tensor in model_editor.iter_tensors(self.model):
      if (
        _is_resource(tensor)
        and tensor not in resolved
        and tensor not in destinations
      ):
        resolved[tensor] = _ANY_VAR

    # Carry variables along the copies until nothing changes. A tensor
    # only goes from no variable, to one, to _ANY_VAR, so this ends.
    changed = True
    while changed:
      changed = False
      for source, destination in resource_copies:
        source_var = resolved.get(source)
        if source_var is None:
          continue
        destination_var = resolved.get(destination)
        if destination_var is None:
          merged = source_var
        elif destination_var == source_var:
          merged = destination_var
        else:
          merged = _ANY_VAR
        if merged != destination_var:
          resolved[destination] = merged
          changed = True
    return resolved

  def var_of(self, resource_tensor: Optional[model_editor.Tensor]) -> _VarId:
    """Return the variable a resource tensor refers to, or _ANY_VAR."""
    if resource_tensor is None:
      return _ANY_VAR
    return self._var_of_tensor.get(resource_tensor, _ANY_VAR)

  def state_label(self, key: _StateKey) -> str:
    """Name a resource variable or variable tensor, for debugging output."""
    if isinstance(key, model_editor.Tensor):
      return f'tensor {key.name}'
    if key == _ANY_VAR:
      return '<unknown>'
    container, shared_name = self._var_names[key]
    name = shared_name.decode('utf-8', errors='replace')
    if container:
      name = f"{container.decode('utf-8', errors='replace')}/{name}"
    return name

  # The reordered operator lists, and processing state

  def append(self, op: model_editor.Operator) -> None:
    """Place an operator next in its subgraph's new operator list."""
    subgraph_index = self.subgraph_index(op)
    self._reordered[subgraph_index].append(op)
    position = self._position_of_op[op]
    if position < self._max_placed[subgraph_index]:
      # An operator originally after this one was placed before it.
      self._moved[subgraph_index] += 1
    else:
      self._max_placed[subgraph_index] = position

  def reordered(
    self, subgraph_index: _SubgraphIndex
  ) -> List[model_editor.Operator]:
    return self._reordered[subgraph_index]

  def is_processed(self, subgraph_index: _SubgraphIndex) -> bool:
    return subgraph_index in self._writes

  def writes(self, subgraph_index: _SubgraphIndex) -> Set[_VarId]:
    """Return the resource variables a processed subgraph writes."""
    return self._writes[subgraph_index]

  def start_processing(self, subgraph_index: _SubgraphIndex) -> None:
    """Note that a subgraph is being processed.

    Raises:
      ValueError: If it is already, so it calls itself.
    """
    if subgraph_index in self._in_progress:
      raise ValueError(f'subgraph {subgraph_index} calls itself')
    self._in_progress.add(subgraph_index)

  def finish_processing(
    self, subgraph_index: _SubgraphIndex, writes: Set[_VarId]
  ) -> None:
    """Record a processed subgraph and the resource variables it writes."""
    self._in_progress.remove(subgraph_index)
    self._writes[subgraph_index] = writes

  def moved_counts(self) -> Dict[_SubgraphIndex, int]:
    """Return how many operators moved, for each processed subgraph."""
    return {index: self._moved[index] for index in sorted(self._writes)}

  def unreached_subgraphs(self) -> List[_SubgraphIndex]:
    return [
      index
      for index in range(len(self.model.subgraphs))
      if not self.is_processed(index)
    ]

  # Pending operators

  def is_to_reorder(self, op: model_editor.Operator) -> bool:
    """Return whether an operator is to be reordered.

    An operator with no outputs can't be pending, as it is placed when one
    of its outputs is first read.
    """
    return op.opcode in self._ops_to_reorder and len(op.outputs) > 0

  def add_pending(self, op: model_editor.Operator, access: _Access) -> None:
    """Hold an operator back until something reads any of its outputs.

    The operator is recorded under each of its output tensors, so a read
    of any one of them finds it.
    """
    subgraph_index = self.subgraph_index(op)
    pending = self._pending[subgraph_index]
    for tensor in op.outputs:
      # __init__ checked that each tensor has a single producer.
      assert tensor not in pending
      pending[tensor] = op
    if access:
      self._pending_access[subgraph_index][op] = access

  def remove_pending(self, op: model_editor.Operator) -> None:
    """Stop holding an operator, before it is placed.

    Its entries for all its outputs are removed, so reads of its other
    outputs no longer find it.
    """
    subgraph_index = self.subgraph_index(op)
    pending = self._pending[subgraph_index]
    for tensor in op.outputs:
      assert pending[tensor] is op
      del pending[tensor]
    self._pending_access[subgraph_index].pop(op, None)

  def is_pending(self, op: model_editor.Operator) -> bool:
    pending = self._pending[self.subgraph_index(op)]
    return pending.get(op.outputs[0]) is op

  def pending_producer(
    self, tensor: Optional[model_editor.Tensor], subgraph_index: _SubgraphIndex
  ) -> Optional[model_editor.Operator]:
    """Return the pending operator producing a tensor, or None if none is."""
    if tensor is None:
      # an absent optional operator input
      return None
    return self._pending[subgraph_index].get(tensor)

  def pending_ops(
    self, subgraph_index: _SubgraphIndex
  ) -> List[model_editor.Operator]:
    """Return a subgraph's pending operators, in their original order.

    Each operator is returned once, though it is recorded under each of
    its outputs. Operators are held in their original order.
    """
    # dict.fromkeys() drops repeats, keeping the first of each in order.
    # It is a copy, so the caller can place operators while iterating.
    return list(dict.fromkeys(self._pending[subgraph_index].values()))

  def pending_conflicts(
    self, op: model_editor.Operator, access: _Access
  ) -> List[model_editor.Operator]:
    """Return the pending operators whose order with op matters.

    They are returned in their original order.
    """
    if not access:
      return []
    pending_access = self._pending_access[self.subgraph_index(op)]
    return [
      pending
      for pending, pending_state in pending_access.items()
      if access.conflicts(pending_state)
    ]


# Placing operators


def _place(context: _Context, op: model_editor.Operator) -> None:
  """Place an operator, after any pending operators it reads.

  Each pending operator producing one of the operator's inputs is placed
  first, after the pending operators it reads in turn. The walk uses an
  explicit stack rather than recursion, as a chain of pending operators
  can be longer than Python's recursion limit.
  """
  subgraph_index = context.subgraph_index(op)
  # Each entry is an operator to place, and its inputs not yet looked at.
  stack: List[
    Tuple[model_editor.Operator, Iterator[Optional[model_editor.Tensor]]]
  ] = [(op, iter(op.inputs))]
  while stack:
    current, inputs = stack[-1]
    for tensor in inputs:
      producer = context.pending_producer(tensor, subgraph_index)
      if producer is not None:
        # Place the producer, and its own pending producers, first; then
        # come back to the rest of current's inputs.
        context.remove_pending(producer)
        stack.append((producer, iter(producer.inputs)))
        break
    else:
      # All of current's pending producers are placed.
      stack.pop()
      context.append(current)


def _place_pending(context: _Context, op: model_editor.Operator) -> None:
  """Place a pending operator now, after any pending operators it reads."""
  context.remove_pending(op)
  _place(context, op)


def _place_all(context: _Context, ops: Iterable[model_editor.Operator]) -> None:
  """Place pending operators in order, skipping any already placed.

  Placing one can place others it reads, so each is checked first.
  """
  for op in ops:
    if context.is_pending(op):
      _place_pending(context, op)


# Processing operators and subgraphs


def _resource_input(
  context: _Context, op: model_editor.Operator
) -> model_editor.Tensor:
  """Return inputs[0] of a READ_VARIABLE or ASSIGN_VARIABLE operator.

  Raises:
    ValueError: If the operator lacks that input.
  """
  if not op.inputs or op.inputs[0] is None:
    raise ValueError(f'{context.describe(op)} has no resource input')
  return op.inputs[0]


def _access(
  context: _Context, op: model_editor.Operator, called_writes: Set[_VarId]
) -> _Access:
  """Return the state an operator reads and writes.

  Args:
    context: The context.
    op: The operator.
    called_writes: The resource variables the subgraphs op calls write.
  """
  reads: _State = set()
  writes: _State = set(called_writes)
  if op.opcode == _Op.READ_VARIABLE:
    reads.add(context.var_of(_resource_input(context, op)))
  elif op.opcode == _Op.ASSIGN_VARIABLE:
    writes.add(context.var_of(_resource_input(context, op)))
  # An operator may update a variable tensor in place, so take it as both
  # read and written.
  for tensor in op.inputs + op.outputs:
    if tensor is not None and tensor.is_variable:
      reads.add(tensor)
      writes.add(tensor)
  return _Access(reads, writes)


def _process_operator(
  context: _Context, op: model_editor.Operator
) -> Set[_VarId]:
  """Handle the next operator of its subgraph, in original order.

  Any subgraphs the operator calls are processed first. Then the pending
  operators whose order with it matters are placed, and the operator is
  held back if it is to be reordered, or else placed now.

  Returns:
    The resource variables the operator writes, if any.
  """
  called_writes: Set[_VarId] = set()
  if op.opcode == _Op.CALL_ONCE:
    options = context.options(op, tflite.CallOnceOptionsT)
    called_writes = _process_subgraph(context, options.initSubgraphIndex)
  elif op.opcode == _Op.IF:
    options = context.options(op, tflite.IfOptionsT)
    called_writes = _process_subgraph(
      context, options.thenSubgraphIndex
    ) | _process_subgraph(context, options.elseSubgraphIndex)
  elif op.opcode == _Op.WHILE:
    options = context.options(op, tflite.WhileOptionsT)
    called_writes = _process_subgraph(
      context, options.condSubgraphIndex
    ) | _process_subgraph(context, options.bodySubgraphIndex)

  access = _access(context, op, called_writes)
  _place_all(context, context.pending_conflicts(op, access))

  # This includes custom operators, such as DECODE, which are taken to be
  # benign: to have no effect beyond their tensors.
  if context.is_to_reorder(op):
    context.add_pending(op, access)
  else:
    _place(context, op)
  return access.resource_writes()


def _dump_ops(
  ops: List[model_editor.Operator], subgraph_index: _SubgraphIndex
) -> None:
  """Print an operator list, for debugging."""
  for index, op in enumerate(ops):
    print(f'op#{index} subgraph#{subgraph_index} {op.opcode_name}')


def _process_subgraph(
  context: _Context, subgraph_index: _SubgraphIndex
) -> Set[_VarId]:
  """Reorder a subgraph's operators, and those of the subgraphs it calls.

  A subgraph is reordered once; later calls return what was learned the
  first time.

  Returns:
    The resource variables the subgraph writes, including through the
    subgraphs it calls.

  Raises:
    ValueError: If the subgraph calls itself, directly or not.
  """
  if context.is_processed(subgraph_index):
    return context.writes(subgraph_index)
  if context.debug:
    print(f'processing subgraph {subgraph_index}')
  context.start_processing(subgraph_index)

  writes: Set[_VarId] = set()
  subgraph = context.model.subgraphs[subgraph_index]

  # Walk the original operator list; the new one is built in the context.
  for op in subgraph.operators:
    writes |= _process_operator(context, op)

  # Place the operators still pending: first those producing the
  # subgraph's outputs, in output order, then any whose outputs nothing
  # reads, in their original order.
  _place_all(
    context,
    [
      producer
      for producer in (
        context.pending_producer(tensor, subgraph_index)
        for tensor in subgraph.outputs
      )
      if producer is not None
    ],
  )
  _place_all(context, context.pending_ops(subgraph_index))

  # Every operator must be placed exactly once.
  reordered = context.reordered(subgraph_index)
  assert len(reordered) == len(subgraph.operators)
  subgraph.operators = list(reordered)

  context.finish_processing(subgraph_index, writes)

  if context.debug:
    labels = sorted(context.state_label(key) for key in writes)
    print(f'finished subgraph {subgraph_index}: writes {labels}')
    _dump_ops(reordered, subgraph_index)
  return writes


def _op_names_to_values(op_names: List[str]) -> FrozenSet[int]:
  """Convert operator names to BuiltinOperator values, ignoring case.

  Raises:
    ValueError: If no name is given, a name is not a builtin operator, or
      a name is of an operator that is never moved. For an unknown name,
      the message suggests the closest operator name, if any is close.
  """
  if not op_names:
    raise ValueError('no operators to reorder')
  op_values = set()
  builtin_operators = {
    key: value
    for key, value in vars(tflite.BuiltinOperator).items()
    if not key.startswith('_')
  }
  for name in op_names:
    value = builtin_operators.get(name.upper())
    if value is None:
      # Suggest a near miss, such as concatenation for concatenate, rather
      # than correct it, which could reorder operators not meant.
      matches = difflib.get_close_matches(name.upper(), builtin_operators, n=1)
      hint = f' (did you mean {matches[0].lower()}?)' if matches else ''
      raise ValueError(f'unknown operator: {name}{hint}')
    if value in _NEVER_MOVED:
      raise ValueError(f'operator cannot be reordered: {name}')
    op_values.add(value)
  return frozenset(op_values)


def reorder_model(
  model: model_editor.Model, op_names: List[str], debug: bool = False
) -> Dict[int, int]:
  """Reorder the named operators of a model in place.

  Each operator of a named kind is moved later in its subgraph, to just
  before the first operator that reads any of its outputs. Operators are
  never moved past an operator that changes what they read.

  Args:
    model: The model, as model_editor.read() returns it.
    op_names: Names of the BuiltinOperator kinds to reorder, such as
      'dequantize' (case insensitive). 'custom' names every custom
      operator.
    debug: Whether to print each subgraph as it is reordered, and the
      subgraphs left as they are because no operator reaches them.

  Returns:
    For each subgraph reordered, by index, how many of its operators were
    moved: placed after an operator that originally came after them.

  Raises:
    ValueError: If no name is given, a name is not a builtin operator or
      is one of IF, WHILE, CALL_ONCE and ASSIGN_VARIABLE, which are never
      moved, the model has an offline memory plan, or the model is not
      valid.
  """
  if _OFFLINE_PLAN_METADATA in model.metadata:
    raise ValueError(
      f'the model has an offline memory plan ({_OFFLINE_PLAN_METADATA} '
      'metadata), which reordering would make invalid'
    )
  context = _Context(model, _op_names_to_values(op_names), debug)
  # Subgraph 0 is the main subgraph; the others are reached through the
  # operators that call them.
  _ = _process_subgraph(context, 0)
  if debug:
    unreached = context.unreached_subgraphs()
    if unreached:
      print(f'subgraphs not reached, left as they are: {unreached}')
  return context.moved_counts()


def _build(model: model_editor.Model) -> bytes:
  """Build a model read with model_editor.read(), as a .tflite flatbuffer.

  Returns:
    The flatbuffer, with its buffer data aligned as the schema requires.
  """
  # read() keeps every buffer, including those of metadata, and build()
  # writes the metadata again into new buffers. Drop the buffers no tensor
  # uses, so the old metadata buffers are not kept as well.
  model_editor.prune_buffers(model)
  # build() aligns the buffer data, so no further alignment pass is needed.
  return bytes(model.build())


def reorder(buffer: bytes, op_names: List[str], debug: bool = False) -> bytes:
  """Reorder the named operators in a .tflite flatbuffer.

  See reorder_model() for the arguments, and how operators are moved.

  Returns:
    The reordered model, with its buffer data aligned as the schema requires.
  """
  model = model_editor.read(buffer)
  reorder_model(model, op_names, debug)
  return _build(model)


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
  """Parse the command line, or argv if given."""
  parser = argparse.ArgumentParser(
    description='Reorder operators next to the operators that consume '
    'their output tensor.'
  )
  parser.add_argument(
    '--input', required=True, help='path for the .tflite input file'
  )
  parser.add_argument(
    '--output', required=True, help='path for the .tflite output file'
  )
  parser.add_argument(
    '--ops',
    required=True,
    # Split the comma separated list, dropping empty names.
    type=lambda s: [name for name in s.split(',') if name],
    help='comma separated names of operators to reorder (case '
    'insensitive); "custom" names every custom operator',
  )
  parser.add_argument(
    '--arena_size',
    type=int,
    help='tensor arena size in bytes for the TFLM interpreter that reports '
    'allocations; defaults to 10 times the model size',
  )
  parser.add_argument(
    '--debug', action='store_true', help='enable debugging output'
  )
  args = parser.parse_args(argv)
  if args.arena_size is not None and args.arena_size <= 0:
    parser.error('--arena_size must be a positive number of bytes')
  # Check the operator names now, before any work is done.
  try:
    _op_names_to_values(args.ops)
  except ValueError as error:
    parser.error(str(error))
  return args


# The seed for the random input data, so that runs of the tool are repeatable.
_INPUT_SEED = 42


def _load_interpreter(buffer: bytes, when: str, arena_size: Optional[int]):
  """Return a TFLM Python interpreter for a .tflite flatbuffer.

  Creating the interpreter allocates the model's tensors, in an arena of
  arena_size bytes, or 10 times the model size if None. Exits with an error
  message, rather than a traceback, if it cannot allocate them, as when the
  arena is too small.
  """
  # Imported here, so that importing this module as a library does not load
  # the TFLM runtime.
  from tflite_micro.python.tflite_micro import runtime

  try:
    return runtime.Interpreter.from_bytes(buffer, arena_size=arena_size)
  except RuntimeError as error:
    # TFLM has already printed the reason, such as how many more bytes the
    # arena needs, to stderr.
    raise SystemExit(
      f'error: the TFLM interpreter could not load the model {when} '
      f'reordering: {error}. If the tensor arena is too small, give a '
      'larger --arena_size.'
    ) from error


def _random_inputs(interpreter, count: int) -> List[np.ndarray]:
  """Return random data for each of the interpreter's count inputs.

  The data is drawn with a fixed seed, matching each input's shape and type:
  floats from [-1, 1), integers from their whole range, and random bytes
  for any other type.
  """
  rng = np.random.default_rng(_INPUT_SEED)
  inputs = []
  for index in range(count):
    details = interpreter.get_input_details(index)
    shape = tuple(int(dim) for dim in details['shape'])
    dtype = np.dtype(details['dtype'])
    if np.issubdtype(dtype, np.floating):
      data = rng.uniform(-1.0, 1.0, shape).astype(dtype)
    elif dtype == np.bool_:
      data = rng.integers(0, 2, shape).astype(np.bool_)
    elif np.issubdtype(dtype, np.integer):
      info = np.iinfo(dtype)
      data = rng.integers(info.min, info.max, shape, dtype, endpoint=True)
    else:
      size = int(np.prod(shape)) * dtype.itemsize
      data = np.frombuffer(rng.bytes(size), dtype).reshape(shape)
    inputs.append(data)
  return inputs


def _run(interpreter, when: str, inputs: List[np.ndarray], outputs: int) -> int:
  """Run inference once, print the allocations, and return the outputs' CRC.

  The CRC32 is computed over the data of each of the interpreter's outputs
  in turn, the number of which is given by outputs. The allocations are
  printed by the interpreter's recording allocator, to stderr.
  """
  for index, data in enumerate(inputs):
    interpreter.set_input(data, index)
  try:
    interpreter.invoke()
  except RuntimeError as error:
    raise SystemExit(
      f'error: inference failed on the model {when} reordering: {error}'
    ) from error

  # Flush, so the heading comes before the report on stderr.
  print(f'\nallocations {when} reordering:', flush=True)
  interpreter.print_allocations()

  crc = 0
  for index in range(outputs):
    data = np.ascontiguousarray(interpreter.get_output(index))
    crc = zlib.crc32(data.tobytes(), crc)
  print(f'output CRC32 {when} reordering: 0x{crc:08x}')
  return crc


def main(argv: Optional[List[str]] = None) -> None:
  """Run the tool, with the command line arguments or argv if given."""
  args = _parse_args(argv)
  buffer = Path(args.input).read_bytes()
  model = model_editor.read(buffer)
  # Reordering does not change the subgraph 0 inputs and outputs.
  input_count = len(model.subgraphs[0].inputs)
  output_count = len(model.subgraphs[0].outputs)

  # The random inputs are drawn once, and given to both runs.
  interpreter = _load_interpreter(buffer, 'before', args.arena_size)
  inputs = _random_inputs(interpreter, input_count)
  crc_before = _run(interpreter, 'before', inputs, output_count)

  moved = reorder_model(model, args.ops, args.debug)
  output = _build(model)
  Path(args.output).write_bytes(output)

  interpreter = _load_interpreter(output, 'after', args.arena_size)
  crc_after = _run(interpreter, 'after', inputs, output_count)
  if crc_after != crc_before:
    print(
      '\nwarning: the output CRC32 changed with reordering, '
      f'from 0x{crc_before:08x} to 0x{crc_after:08x}'
    )

  print()
  for subgraph_index, count in moved.items():
    total = len(model.subgraphs[subgraph_index].operators)
    print(f'subgraph {subgraph_index}: moved {count} of {total} operators')
  print('\nreordering and alignment completed.')


if __name__ == '__main__':
  main()
