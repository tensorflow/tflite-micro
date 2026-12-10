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
"""Tests for model_editor module."""

import flatbuffers
import numpy as np
import unittest
from tflite_micro.tensorflow.lite.micro.python import (
  schema_py_generated as tflite,
)
from tflite_micro.tensorflow.lite.micro.tools import model_editor
from tflite_micro.tensorflow.lite.micro.tools.model_editor import (
  Buffer,
  Model,
  Operator,
  Quantization,
  Subgraph,
  Tensor,
)


def _pack_model(model_t: tflite.ModelT) -> bytes:
  """Pack a ModelT into a flatbuffer."""
  builder = flatbuffers.Builder(1024)
  builder.Finish(model_t.Pack(builder))
  return bytes(builder.Output())


class TestBasicModel(unittest.TestCase):
  """Test basic model with tensors and operators."""

  @classmethod
  def setUpClass(cls):
    """Build model once for all tests in this class."""
    cls.input_data = np.array([[1, 2, 3, 4, 5]], dtype=np.int8)
    cls.weights_data = np.array([[1], [2], [3], [4], [5]], dtype=np.int8)

    cls.model = Model(
      description="Test model",
      subgraphs=[
        Subgraph(
          operators=[
            Operator(
              opcode=tflite.BuiltinOperator.FULLY_CONNECTED,
              inputs=[
                Tensor(
                  shape=(1, 5),
                  dtype=tflite.TensorType.INT8,
                  data=cls.input_data,
                  name="input",
                ),
                Tensor(
                  shape=(5, 1),
                  dtype=tflite.TensorType.INT8,
                  data=cls.weights_data,
                  name="weights",
                ),
              ],
              outputs=[
                Tensor(
                  shape=(1, 1), dtype=tflite.TensorType.INT8, name="output"
                )
              ],
            )
          ]
        )
      ],
    )

    # Build the model to a flatbuffer byte array. This exercises the
    # model_editor's build path, which converts the high-level Model API
    # representation into the binary TFLite format.
    fb = cls.model.build()

    # Read the flatbuffer back through model_editor.read() to create a
    # loopback model. This exercises the read path, which parses the
    # flatbuffer and reconstructs a high-level Model representation. The
    # loopback model should be semantically equivalent to cls.model,
    # demonstrating that build() and read() are inverse operations.
    cls.loopback_model = model_editor.read(fb)

    # Parse the same flatbuffer using the low-level TFLite schema interface
    # (ModelT from schema_py_generated). This provides direct access to the
    # raw flatbuffer structure, allowing us to verify that model_editor
    # encodes data correctly at the binary level. We compare fb_model
    # (low-level) against loopback_model (high-level) to ensure both
    # representations are consistent.
    cls.fb_model = tflite.ModelT.InitFromPackedBuf(fb, 0)

  def test_description(self):
    """Verify model description is preserved through loopback."""
    self.assertEqual(self.fb_model.description, b"Test model")
    self.assertEqual(self.loopback_model.description, "Test model")

  def test_counts(self):
    """Verify subgraph, tensor, and operator counts."""
    self.assertEqual(len(self.fb_model.subgraphs), 1)
    self.assertEqual(len(self.loopback_model.subgraphs), 1)

    fb_sg = self.fb_model.subgraphs[0]
    loopback_sg = self.loopback_model.subgraphs[0]

    self.assertEqual(len(fb_sg.tensors), 3)
    self.assertEqual(len(loopback_sg.tensors), 3)

    self.assertEqual(len(fb_sg.operators), 1)
    self.assertEqual(len(loopback_sg.operators), 1)

  def test_tensor_names(self):
    """Verify tensor names are preserved."""
    fb_sg = self.fb_model.subgraphs[0]
    loopback_sg = self.loopback_model.subgraphs[0]

    # Check that all expected tensor names are present
    fb_names = {t.name for t in fb_sg.tensors}
    self.assertEqual(fb_names, {b"input", b"weights", b"output"})

    loopback_names = {t.name for t in loopback_sg.tensors}
    self.assertEqual(loopback_names, {"input", "weights", "output"})

  def test_tensor_properties(self):
    """Verify tensor shapes and dtypes."""
    fb_sg = self.fb_model.subgraphs[0]
    loopback_sg = self.loopback_model.subgraphs[0]

    # Input tensor
    input_fb = next(t for t in fb_sg.tensors if t.name == b"input")
    input_loopback = next(t for t in loopback_sg.tensors if t.name == "input")
    self.assertEqual(list(input_fb.shape), [1, 5])
    self.assertEqual(input_loopback.shape, (1, 5))
    self.assertEqual(input_fb.type, tflite.TensorType.INT8)
    self.assertEqual(input_loopback.dtype, tflite.TensorType.INT8)

    # Weights tensor
    weights_fb = next(t for t in fb_sg.tensors if t.name == b"weights")
    weights_loopback = next(
      t for t in loopback_sg.tensors if t.name == "weights"
    )
    self.assertEqual(list(weights_fb.shape), [5, 1])
    self.assertEqual(weights_loopback.shape, (5, 1))
    self.assertEqual(weights_fb.type, tflite.TensorType.INT8)
    self.assertEqual(weights_loopback.dtype, tflite.TensorType.INT8)

    # Output tensor
    output_fb = next(t for t in fb_sg.tensors if t.name == b"output")
    output_loopback = next(t for t in loopback_sg.tensors if t.name == "output")
    self.assertEqual(list(output_fb.shape), [1, 1])
    self.assertEqual(output_loopback.shape, (1, 1))
    self.assertEqual(output_fb.type, tflite.TensorType.INT8)
    self.assertEqual(output_loopback.dtype, tflite.TensorType.INT8)

  def test_tensor_data(self):
    """Verify tensor data and buffer access."""
    fb_sg = self.fb_model.subgraphs[0]
    loopback_sg = self.loopback_model.subgraphs[0]

    # Input tensor data
    input_buffer = self.fb_model.buffers[fb_sg.tensors[0].buffer]
    self.assertIsNotNone(input_buffer.data)
    self.assertEqual(bytes(input_buffer.data), self.input_data.tobytes())

    self.assertIsNotNone(loopback_sg.tensors[0].array)
    np.testing.assert_array_equal(loopback_sg.tensors[0].array, self.input_data)

    # Weights tensor data
    weights_buffer = self.fb_model.buffers[fb_sg.tensors[1].buffer]
    self.assertIsNotNone(weights_buffer.data)
    self.assertEqual(bytes(weights_buffer.data), self.weights_data.tobytes())

    self.assertIsNotNone(loopback_sg.tensors[1].array)
    np.testing.assert_array_equal(
      loopback_sg.tensors[1].array, self.weights_data
    )

    # Output tensor has no data
    self.assertEqual(fb_sg.tensors[2].buffer, 0)
    self.assertIsNone(loopback_sg.tensors[2].array)

  def test_buffer_allocation(self):
    """Verify buffer allocation and zero convention."""
    fb_sg = self.fb_model.subgraphs[0]
    loopback_sg = self.loopback_model.subgraphs[0]

    # Exact buffer count: buffer 0 (empty) + input + weights = 3 total
    self.assertEqual(len(self.fb_model.buffers), 3)
    self.assertEqual(len(self.loopback_model.buffers), 3)

    # Buffer 0 is empty
    buffer_zero = self.fb_model.buffers[0]
    self.assertTrue(buffer_zero.data is None or len(buffer_zero.data) == 0)

    # Verify each buffer is referenced by exactly the expected tensor
    # Buffer 0 -> output tensor (no data)
    output_tensor = next(t for t in fb_sg.tensors if t.name == b"output")
    self.assertEqual(output_tensor.buffer, 0)

    # Buffer 1 and 2 -> input and weights (order may vary)
    input_tensor = next(t for t in fb_sg.tensors if t.name == b"input")
    weights_tensor = next(t for t in fb_sg.tensors if t.name == b"weights")
    self.assertNotEqual(input_tensor.buffer, 0)
    self.assertNotEqual(weights_tensor.buffer, 0)
    self.assertIn(input_tensor.buffer, [1, 2])
    self.assertIn(weights_tensor.buffer, [1, 2])

    # Tensors with data point to non-zero buffers in loopback model
    loopback_input_tensor = next(
      t for t in loopback_sg.tensors if t.name == "input"
    )
    self.assertIsNotNone(loopback_input_tensor.buffer)
    self.assertIsNotNone(loopback_input_tensor.buffer.index)
    self.assertNotEqual(loopback_input_tensor.buffer.index, 0)
    self.assertEqual(len(loopback_input_tensor.buffer.data), 5)
    self.assertEqual(
      bytes(loopback_input_tensor.buffer.data), self.input_data.tobytes()
    )

  def test_operator_references(self):
    """Verify operators reference correct tensors."""
    fb_sg = self.fb_model.subgraphs[0]
    loopback_sg = self.loopback_model.subgraphs[0]

    # Operator input/output references
    self.assertEqual(len(fb_sg.operators[0].inputs), 2)
    self.assertEqual(
      [t.name for t in loopback_sg.operators[0].inputs], ["input", "weights"]
    )

    self.assertEqual(len(fb_sg.operators[0].outputs), 1)
    self.assertEqual(
      [t.name for t in loopback_sg.operators[0].outputs], ["output"]
    )

    # Operator indices are in bounds
    num_tensors = len(fb_sg.tensors)
    for idx in list(fb_sg.operators[0].inputs) + list(
      fb_sg.operators[0].outputs
    ):
      self.assertGreaterEqual(idx, 0)
      self.assertLess(idx, num_tensors)

  def test_operator_codes(self):
    """Verify operator code table is correctly populated."""
    loopback_sg = self.loopback_model.subgraphs[0]

    self.assertIsNotNone(self.fb_model.operatorCodes)
    self.assertEqual(len(self.fb_model.operatorCodes), 1)
    self.assertEqual(
      self.fb_model.operatorCodes[0].builtinCode,
      tflite.BuiltinOperator.FULLY_CONNECTED,
    )

    self.assertEqual(len(self.loopback_model.operator_codes), 1)
    self.assertIsNotNone(loopback_sg.operators[0].opcode_index)
    loopback_opcode = self.loopback_model.operator_codes[
      loopback_sg.operators[0].opcode_index
    ]
    self.assertEqual(
      loopback_opcode.builtin_code, tflite.BuiltinOperator.FULLY_CONNECTED
    )


class TestFileFormat(unittest.TestCase):
  """Test the .tflite file-level framing of built flatbuffers."""

  def test_build_writes_file_identifier(self):
    """A built flatbuffer carries the TFL3 identifier at bytes 4-7."""
    fb = Model(subgraphs=[Subgraph()]).build()
    self.assertEqual(bytes(fb[4:8]), b"TFL3")

  def test_build_declares_schema_version(self):
    """A model built from scratch declares schema version 3."""
    fb = Model(subgraphs=[Subgraph()]).build()
    self.assertEqual(tflite.ModelT.InitFromPackedBuf(fb, 0).version, 3)

  def test_build_keeps_declared_version(self):
    """build() preserves the version a model already declares."""
    model = model_editor.read(bytes(Model(subgraphs=[Subgraph()]).build()))
    # The editor exposes no setter for a model's schema version.
    model._fb.version = 4
    fb = model.build()
    self.assertEqual(tflite.ModelT.InitFromPackedBuf(fb, 0).version, 4)

  def test_build_aligns_buffer_data(self):
    """Buffer data starts at a multiple of 16 bytes, as the schema asks."""
    # Odd sizes and names misalign whatever the builder writes after them.
    tensors = [
      Tensor(
        shape=(n,),
        dtype=tflite.TensorType.INT8,
        data=np.arange(n, dtype=np.int8),
        name="t" * n,
      )
      for n in (1, 3, 5, 7, 17)
    ]
    model = Model(
      subgraphs=[Subgraph(tensors=tensors)],
      metadata={"m": b"\x01\x02\x03"},
    )
    for fb in (model.build(), model_editor.read(bytes(model.build())).build()):
      root = tflite.Model.GetRootAs(fb)
      starts = []
      for i in range(root.BuffersLength()):
        buf = root.Buffers(i)
        if buf.DataLength():
          # Field offset 4 is the vtable slot of Buffer.data.
          starts.append(buf._tab.Vector(buf._tab.Offset(4)))
      self.assertEqual(len(starts), 6)
      self.assertEqual([s % 16 for s in starts], [0] * len(starts))

  def test_build_omits_empty_vectors(self):
    """build() omits empty vectors, as the C++ object API does."""
    x = Tensor(shape=(1,), dtype=tflite.TensorType.INT8, name="x")
    y = Tensor(shape=(1,), dtype=tflite.TensorType.INT8, name="y")
    op = Operator(opcode=tflite.BuiltinOperator.ABS, inputs=[x], outputs=[y])
    model = model_editor.read(
      bytes(Model(subgraphs=[Subgraph(operators=[op])]).build())
    )
    # The editor exposes no setter for an operator's intermediates.
    model.subgraphs[0].operators[0]._fb.intermediates = []
    root = tflite.Model.GetRootAs(model.build())
    self.assertTrue(root.MetadataIsNone())
    self.assertTrue(root.Buffers(0).DataIsNone())
    self.assertTrue(root.Subgraphs(0).InputsIsNone())
    self.assertTrue(root.Subgraphs(0).Operators(0).IntermediatesIsNone())
    # The editor's own objects keep their empty fields.
    self.assertEqual(model.subgraphs[0].operators[0]._fb.intermediates, [])


class TestOperatorIndex(unittest.TestCase):
  """Test that read() and build() set Operator.index."""

  def build_model(self) -> Model:
    """Build a model with two chained operators, created inline so no
    index is assigned at construction."""
    act = Tensor(shape=(1,), dtype=tflite.TensorType.INT8, name="act")
    mid = Tensor(shape=(1,), dtype=tflite.TensorType.INT8, name="mid")
    out = Tensor(shape=(1,), dtype=tflite.TensorType.INT8, name="out")
    return Model(
      subgraphs=[
        Subgraph(
          operators=[
            Operator(
              opcode=tflite.BuiltinOperator.ABS, inputs=[act], outputs=[mid]
            ),
            Operator(
              opcode=tflite.BuiltinOperator.ABS, inputs=[mid], outputs=[out]
            ),
          ]
        )
      ]
    )

  def test_build_sets_index(self):
    """Operators carry their subgraph position after build()."""
    model = self.build_model()
    self.assertIsNone(model.subgraphs[0].operators[1].index)
    model.build()
    self.assertEqual([op.index for op in model.subgraphs[0].operators], [0, 1])

  def test_read_sets_index(self):
    """Operators carry their subgraph position after read()."""
    model = model_editor.read(bytes(self.build_model().build()))
    self.assertEqual([op.index for op in model.subgraphs[0].operators], [0, 1])


class TestAdvancedModel(unittest.TestCase):
  """Test multiple operators, custom ops, shared tensors, and mixed references."""

  @classmethod
  def setUpClass(cls):
    """Build model once for all tests in this class."""
    cls.input_data = np.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]], dtype=np.int8)
    cls.weights_data = np.array(
      [[1], [2], [3], [4], [5], [6], [7], [8], [9], [10]], dtype=np.int8
    )
    cls.bias_data = np.array([10], dtype=np.int8)
    # Int16 data to test endianness: values that will show byte order issues
    cls.int16_data = np.array(
      [256, 512, 1024], dtype=np.int16
    )  # 0x0100, 0x0200, 0x0400

    # Pre-declare shared tensor (output of FC, input to custom op)
    cls.hidden = Tensor(
      shape=(1, 1), dtype=tflite.TensorType.INT8, name="hidden"
    )

    # Create explicit shared buffer to test buffer sharing between tensors
    cls.shared_buffer_data = np.array([100, 127], dtype=np.int8)
    cls.shared_buf = Buffer(data=cls.shared_buffer_data.tobytes())

    cls.model = Model(
      description="Advanced model",
      metadata={
        "version": b"1.0.0",
        "author": b"test_suite",
        "custom_data": bytes([0xDE, 0xAD, 0xBE, 0xEF]),
      },
      subgraphs=[
        Subgraph(
          tensors=[
            cls.hidden,  # Mixed: pre-declared shared tensor
            # Int16 tensor to test endianness
            Tensor(
              shape=(3,),
              dtype=tflite.TensorType.INT16,
              data=cls.int16_data,
              name="int16_tensor",
            ),
            # Two tensors sharing same buffer to test buffer deduplication
            Tensor(
              shape=(2,),
              dtype=tflite.TensorType.INT8,
              buffer=cls.shared_buf,
              name="shared_buf_tensor1",
            ),
            Tensor(
              shape=(2,),
              dtype=tflite.TensorType.INT8,
              buffer=cls.shared_buf,
              name="shared_buf_tensor2",
            ),
          ],
          operators=[
            # Multiple operators: FULLY_CONNECTED
            Operator(
              opcode=tflite.BuiltinOperator.FULLY_CONNECTED,
              inputs=[
                Tensor(
                  shape=(1, 10),
                  dtype=tflite.TensorType.INT8,
                  data=cls.input_data,
                  name="input",
                ),
                Tensor(
                  shape=(10, 1),
                  dtype=tflite.TensorType.INT8,
                  data=cls.weights_data,
                  name="weights",
                ),
              ],
              outputs=[cls.hidden],  # Shared: reference to pre-declared
            ),
            # Custom operator
            Operator(
              opcode=tflite.BuiltinOperator.CUSTOM,
              custom_code="MyCustomOp",
              inputs=[cls.hidden],  # Shared: reuse hidden tensor
              outputs=[
                Tensor(
                  shape=(1, 1), dtype=tflite.TensorType.INT8, name="processed"
                )
              ],
            ),
            # Multiple operators: ADD
            Operator(
              opcode=tflite.BuiltinOperator.ADD,
              inputs=[
                Tensor(
                  shape=(1, 1),
                  dtype=tflite.TensorType.INT8,
                  name="processed_ref",  # Mixed: inline tensor
                ),
                Tensor(
                  shape=(1, 1),
                  dtype=tflite.TensorType.INT8,
                  data=cls.bias_data,
                  name="bias",
                ),
              ],
              outputs=[
                Tensor(
                  shape=(1, 1), dtype=tflite.TensorType.INT8, name="output"
                )
              ],
            ),
          ],
        )
      ],
    )

    fb = cls.model.build()
    cls.loopback_model = model_editor.read(fb)
    cls.fb_model = tflite.ModelT.InitFromPackedBuf(fb, 0)

  def test_operator_counts(self):
    """Verify correct number of operators."""
    fb_sg = self.fb_model.subgraphs[0]
    loopback_sg = self.loopback_model.subgraphs[0]

    self.assertEqual(len(fb_sg.operators), 3)
    self.assertEqual(len(loopback_sg.operators), 3)

  def test_operator_code_table(self):
    """Verify operator code table contains all operator types."""
    self.assertEqual(len(self.fb_model.operatorCodes), 3)
    self.assertEqual(len(self.loopback_model.operator_codes), 3)

    opcodes_fb = {op.builtinCode for op in self.fb_model.operatorCodes}
    self.assertIn(tflite.BuiltinOperator.FULLY_CONNECTED, opcodes_fb)
    self.assertIn(tflite.BuiltinOperator.CUSTOM, opcodes_fb)
    self.assertIn(tflite.BuiltinOperator.ADD, opcodes_fb)

    opcodes_loopback = {
      op.builtin_code for op in self.loopback_model.operator_codes
    }
    self.assertIn(tflite.BuiltinOperator.FULLY_CONNECTED, opcodes_loopback)
    self.assertIn(tflite.BuiltinOperator.CUSTOM, opcodes_loopback)
    self.assertIn(tflite.BuiltinOperator.ADD, opcodes_loopback)

  def test_custom_operator(self):
    """Verify custom operator code preservation."""
    loopback_sg = self.loopback_model.subgraphs[0]

    # Custom code in operator code table
    custom_opcode_fb = next(
      op
      for op in self.fb_model.operatorCodes
      if op.builtinCode == tflite.BuiltinOperator.CUSTOM
    )
    self.assertEqual(custom_opcode_fb.customCode, b"MyCustomOp")

    custom_opcode_loopback = next(
      op
      for op in self.loopback_model.operator_codes
      if op.builtin_code == tflite.BuiltinOperator.CUSTOM
    )
    self.assertEqual(custom_opcode_loopback.custom_code, "MyCustomOp")

    # Custom operator references custom code
    custom_op_loopback = loopback_sg.operators[1]
    self.assertEqual(custom_op_loopback.opcode, tflite.BuiltinOperator.CUSTOM)
    self.assertEqual(custom_op_loopback.custom_code, "MyCustomOp")

  def test_shared_tensor_references(self):
    """Verify tensors shared between operators."""
    fb_sg = self.fb_model.subgraphs[0]
    loopback_sg = self.loopback_model.subgraphs[0]

    # Hidden tensor is at index 0 (pre-declared)
    self.assertEqual(fb_sg.tensors[0].name, b"hidden")
    self.assertEqual(loopback_sg.tensors[0].name, "hidden")

    # FC operator outputs to hidden
    self.assertEqual(
      [t.name for t in loopback_sg.operators[0].outputs], ["hidden"]
    )

    # Custom operator inputs from hidden
    self.assertEqual(
      [t.name for t in loopback_sg.operators[1].inputs], ["hidden"]
    )

    # Same Tensor object is referenced by both operators
    fc_output = loopback_sg.operators[0].outputs[0]
    custom_input = loopback_sg.operators[1].inputs[0]
    self.assertIs(fc_output, custom_input)

  def test_mixed_tensor_references(self):
    """Verify mix of pre-declared and inline tensors."""
    fb_sg = self.fb_model.subgraphs[0]
    loopback_sg = self.loopback_model.subgraphs[0]

    # Total: hidden, int16_tensor, shared_buf_tensor1, shared_buf_tensor2 (pre-declared)
    # + input, weights, processed, processed_ref, bias, output (inline from operators)
    self.assertEqual(len(fb_sg.tensors), 10)
    self.assertEqual(len(loopback_sg.tensors), 10)

  def test_int16_endianness(self):
    """Verify int16 data is stored in little-endian byte order."""
    fb_sg = self.fb_model.subgraphs[0]
    loopback_sg = self.loopback_model.subgraphs[0]

    # Find int16 tensor by name
    int16_tensor_fb = next(
      t for t in fb_sg.tensors if t.name == b"int16_tensor"
    )
    int16_tensor_loopback = next(
      t for t in loopback_sg.tensors if t.name == "int16_tensor"
    )

    # Verify dtype
    self.assertEqual(int16_tensor_fb.type, tflite.TensorType.INT16)
    self.assertEqual(int16_tensor_loopback.dtype, tflite.TensorType.INT16)

    # Check flatbuffer buffer has correct little-endian bytes
    # For [256, 512, 1024] = [0x0100, 0x0200, 0x0400]
    # Little-endian bytes: [0x00, 0x01, 0x00, 0x02, 0x00, 0x04]
    int16_buffer_fb = self.fb_model.buffers[int16_tensor_fb.buffer]
    self.assertIsNotNone(int16_buffer_fb.data)
    expected_bytes = self.int16_data.astype(np.int16).astype('<i2').tobytes()
    self.assertEqual(bytes(int16_buffer_fb.data), expected_bytes)

    # Verify loopback reads it back correctly as int16 values
    self.assertIsNotNone(int16_tensor_loopback.array)
    np.testing.assert_array_equal(int16_tensor_loopback.array, self.int16_data)

    # Verify buffer object provides correct bytes
    self.assertEqual(bytes(int16_tensor_loopback.buffer.data), expected_bytes)

  def test_metadata(self):
    """Verify metadata key-value pairs are preserved."""
    # Check flatbuffer metadata structure
    self.assertIsNotNone(self.fb_model.metadata)
    self.assertEqual(len(self.fb_model.metadata), 3)

    # Build name->buffer mapping from flatbuffer
    metadata_map_fb = {}
    for entry in self.fb_model.metadata:
      buffer_idx = entry.buffer
      self.assertLess(buffer_idx, len(self.fb_model.buffers))
      buffer = self.fb_model.buffers[buffer_idx]
      if buffer.data is not None:
        metadata_map_fb[entry.name] = bytes(buffer.data)

    # Verify flatbuffer metadata values
    self.assertEqual(metadata_map_fb[b"version"], b"1.0.0")
    self.assertEqual(metadata_map_fb[b"author"], b"test_suite")
    self.assertEqual(
      metadata_map_fb[b"custom_data"], bytes([0xDE, 0xAD, 0xBE, 0xEF])
    )

    # Check loopback model metadata
    self.assertIsNotNone(self.loopback_model.metadata)
    self.assertEqual(len(self.loopback_model.metadata), 3)

    # Verify loopback metadata values (decoded from bytes)
    self.assertEqual(self.loopback_model.metadata["version"], b"1.0.0")
    self.assertEqual(self.loopback_model.metadata["author"], b"test_suite")
    self.assertEqual(
      self.loopback_model.metadata["custom_data"],
      bytes([0xDE, 0xAD, 0xBE, 0xEF]),
    )

  def test_buffer_allocation(self):
    """Verify no orphaned buffers and shared buffer deduplication."""
    fb_sg = self.fb_model.subgraphs[0]
    loopback_sg = self.loopback_model.subgraphs[0]

    # Collect all buffer references (from tensors and metadata)
    referenced_buffers = {0}  # Buffer 0 is special (always referenced)

    # Collect buffer references from tensors
    for tensor in fb_sg.tensors:
      referenced_buffers.add(tensor.buffer)

    # Collect buffer references from metadata
    for entry in self.fb_model.metadata:
      referenced_buffers.add(entry.buffer)

    # Verify no orphaned buffers (all buffers are referenced)
    for i in range(len(self.fb_model.buffers)):
      self.assertIn(
        i,
        referenced_buffers,
        f"Buffer {i} is orphaned (not referenced by any tensor or metadata)",
      )

    # Verify shared buffer deduplication: two tensors share one buffer
    tensor1_fb = next(
      t for t in fb_sg.tensors if t.name == b"shared_buf_tensor1"
    )
    tensor2_fb = next(
      t for t in fb_sg.tensors if t.name == b"shared_buf_tensor2"
    )

    # Both tensors should point to the same buffer index
    self.assertEqual(tensor1_fb.buffer, tensor2_fb.buffer)
    self.assertNotEqual(tensor1_fb.buffer, 0)

    # Verify loopback preserves shared buffer (same Buffer object)
    tensor1_loopback = next(
      t for t in loopback_sg.tensors if t.name == "shared_buf_tensor1"
    )
    tensor2_loopback = next(
      t for t in loopback_sg.tensors if t.name == "shared_buf_tensor2"
    )

    self.assertIs(tensor1_loopback.buffer, tensor2_loopback.buffer)
    self.assertEqual(
      bytes(tensor1_loopback.buffer.data), self.shared_buffer_data.tobytes()
    )
    self.assertEqual(
      bytes(tensor2_loopback.buffer.data), self.shared_buffer_data.tobytes()
    )


class TestQuantization(unittest.TestCase):
  """Test per-tensor and per-channel quantization parameters."""

  @classmethod
  def setUpClass(cls):
    """Build model once for all tests in this class."""
    # Per-channel quantization parameters
    cls.per_channel_scales = [0.1, 0.2, 0.3, 0.4]
    cls.per_channel_zeros = [0, 1, 2, 3]

    cls.model = Model(
      description="Quantization test model",
      subgraphs=[
        Subgraph(
          tensors=[
            # Per-tensor quantized tensor (single scale/zero_point)
            Tensor(
              shape=(1, 10),
              dtype=tflite.TensorType.INT8,
              data=np.ones((1, 10), dtype=np.int8),
              name="per_tensor",
              quantization=Quantization(scales=0.5, zero_points=10),
            ),
            # Per-channel quantized tensor (array of scales/zero_points, axis)
            Tensor(
              shape=(4, 10),
              dtype=tflite.TensorType.INT8,
              data=np.ones((4, 10), dtype=np.int8),
              name="per_channel",
              quantization=Quantization(
                scales=cls.per_channel_scales,
                zero_points=cls.per_channel_zeros,
                axis=0,
              ),
            ),
          ]
        )
      ],
    )

    fb = cls.model.build()
    cls.loopback_model = model_editor.read(fb)
    cls.fb_model = tflite.ModelT.InitFromPackedBuf(fb, 0)

  def test_per_tensor_quantization_flatbuffer(self):
    """Verify per-tensor quantization in flatbuffer encoding."""
    fb_sg = self.fb_model.subgraphs[0]

    tensor = next(t for t in fb_sg.tensors if t.name == b"per_tensor")
    self.assertIsNotNone(tensor.quantization)

    # Scale and zero_point encoded as single-element arrays
    self.assertIsNotNone(tensor.quantization.scale)
    self.assertEqual(len(tensor.quantization.scale), 1)
    self.assertEqual(tensor.quantization.scale[0], 0.5)

    self.assertIsNotNone(tensor.quantization.zeroPoint)
    self.assertEqual(len(tensor.quantization.zeroPoint), 1)
    self.assertEqual(tensor.quantization.zeroPoint[0], 10)

  def test_per_tensor_quantization_loopback(self):
    """Verify per-tensor quantization in loopback model."""
    loopback_sg = self.loopback_model.subgraphs[0]

    tensor = next(t for t in loopback_sg.tensors if t.name == "per_tensor")
    self.assertIsNotNone(tensor.quantization)

    # Read back as lists
    self.assertEqual(tensor.quantization.scales, [0.5])
    self.assertEqual(tensor.quantization.zero_points, [10])
    self.assertIsNone(tensor.quantization.axis)

  def test_per_channel_quantization_flatbuffer(self):
    """Verify per-channel quantization in flatbuffer encoding."""
    fb_sg = self.fb_model.subgraphs[0]

    tensor = next(t for t in fb_sg.tensors if t.name == b"per_channel")
    self.assertIsNotNone(tensor.quantization)

    # All scales encoded
    self.assertIsNotNone(tensor.quantization.scale)
    self.assertEqual(len(tensor.quantization.scale), 4)
    self.assertEqual(list(tensor.quantization.scale), self.per_channel_scales)

    # All zero_points encoded
    self.assertIsNotNone(tensor.quantization.zeroPoint)
    self.assertEqual(len(tensor.quantization.zeroPoint), 4)
    self.assertEqual(
      list(tensor.quantization.zeroPoint), self.per_channel_zeros
    )

    # Axis encoded as quantizedDimension
    self.assertEqual(tensor.quantization.quantizedDimension, 0)

  def test_per_channel_quantization_loopback(self):
    """Verify per-channel quantization in loopback model."""
    loopback_sg = self.loopback_model.subgraphs[0]

    tensor = next(t for t in loopback_sg.tensors if t.name == "per_channel")
    self.assertIsNotNone(tensor.quantization)

    # Read back as lists
    self.assertEqual(tensor.quantization.scales, self.per_channel_scales)
    self.assertEqual(tensor.quantization.zero_points, self.per_channel_zeros)
    self.assertEqual(tensor.quantization.axis, 0)


class TestReadModifyWrite(unittest.TestCase):
  """Test read-modify-write workflows."""

  @classmethod
  def setUpClass(cls):
    """Create a simple base model for modification tests."""
    cls.original_data = np.array([[1, 2, 3]], dtype=np.int8)
    cls.model = Model(
      description="Base model",
      metadata={"original": b"metadata"},
      subgraphs=[
        Subgraph(
          tensors=[
            Tensor(
              shape=(1, 3),
              dtype=tflite.TensorType.INT8,
              data=cls.original_data,
              name="weights",
            ),
            Tensor(shape=(1, 3), dtype=tflite.TensorType.INT8, name="input"),
            Tensor(shape=(1, 3), dtype=tflite.TensorType.INT8, name="output"),
          ]
        )
      ],
    )

    cls.fb = cls.model.build()

  def test_modify_tensor_data(self):
    """Read model, modify tensor data, write back, verify."""
    # Read the model
    model2 = model_editor.read(self.fb)

    # Modify tensor data using array setter (high-level API)
    weights_tensor = next(
      t for t in model2.subgraphs[0].tensors if t.name == "weights"
    )
    new_data = np.array([[10, 20, 30]], dtype=np.int8)
    weights_tensor.array = new_data  # Uses array setter

    # Build modified model
    fb2 = model2.build()

    # Read back and verify modification
    model3 = model_editor.read(fb2)
    modified_weights = next(
      t for t in model3.subgraphs[0].tensors if t.name == "weights"
    )
    np.testing.assert_array_equal(modified_weights.array, new_data)

    # Verify other tensors unchanged
    self.assertEqual(len(model3.subgraphs[0].tensors), 3)

  def test_add_tensor_and_operator(self):
    """Read model, add new tensor and operator, write back, verify."""
    # Read the model
    model2 = model_editor.read(self.fb)
    sg = model2.subgraphs[0]

    # Get existing tensors
    input_tensor = next(t for t in sg.tensors if t.name == "input")
    output_tensor = next(t for t in sg.tensors if t.name == "output")

    # Add new tensor using imperative API
    new_weights = np.array([[5, 10, 15]], dtype=np.int8)
    new_weights_tensor = sg.add_tensor(
      shape=(1, 3),
      dtype=tflite.TensorType.INT8,
      data=new_weights,
      name="new_weights",
    )

    # Add new operator using imperative API
    sg.add_operator(
      opcode=tflite.BuiltinOperator.ADD,
      inputs=[input_tensor, new_weights_tensor],
      outputs=[output_tensor],
    )

    # Build modified model
    fb2 = model2.build()

    # Read back and verify additions
    model3 = model_editor.read(fb2)
    sg3 = model3.subgraphs[0]

    # Verify tensor was added
    self.assertEqual(len(sg3.tensors), 4)
    added_tensor = next(t for t in sg3.tensors if t.name == "new_weights")
    self.assertIsNotNone(added_tensor)
    np.testing.assert_array_equal(added_tensor.array, new_weights)

    # Verify operator was added
    self.assertEqual(len(sg3.operators), 1)
    added_op = sg3.operators[0]
    self.assertEqual(
      [t.name for t in added_op.inputs], ["input", "new_weights"]
    )
    self.assertEqual([t.name for t in added_op.outputs], ["output"])

  def test_modify_metadata(self):
    """Read model, modify metadata, write back, verify."""
    # Read the model
    model2 = model_editor.read(self.fb)

    # Modify existing metadata
    model2.metadata["original"] = b"modified_metadata"

    # Add new metadata
    model2.metadata["new_key"] = b"new_value"

    # Build modified model
    fb2 = model2.build()

    # Read back and verify modifications
    model3 = model_editor.read(fb2)

    self.assertEqual(len(model3.metadata), 2)
    self.assertEqual(model3.metadata["original"], b"modified_metadata")
    self.assertEqual(model3.metadata["new_key"], b"new_value")

  def test_metadata_stored_once(self):
    """Building a read model stores each metadata value once."""
    buffers = len(model_editor.read(self.fb).buffers)
    model = model_editor.read(self.fb)
    model.metadata["original"] = b"modified_metadata"
    rebuilt = model_editor.read(model.build())
    self.assertEqual(len(rebuilt.buffers), buffers)
    self.assertEqual(rebuilt.metadata["original"], b"modified_metadata")

  def test_deleted_metadata_leaves_no_data(self):
    """Deleting a read metadata entry drops its value from the model."""
    model = model_editor.read(self.fb)
    del model.metadata["original"]
    fb = bytes(model.build())
    self.assertNotIn(b"metadata", fb)


class TestSubgraphInputsOutputs(unittest.TestCase):
  """Test subgraph inputs and outputs are set correctly."""

  def test_subgraph_inputs_outputs_set(self):
    """Verify subgraph inputs/outputs are set in the flatbuffer."""
    input_t = Tensor(shape=(1, 4), dtype=tflite.TensorType.INT8, name="input")
    output_t = Tensor(shape=(1, 4), dtype=tflite.TensorType.INT8, name="output")
    weights = Tensor(
      shape=(4, 4),
      dtype=tflite.TensorType.INT8,
      data=np.array([[1, 2, 3, 4]] * 4, dtype=np.int8),
      name="weights",
    )

    model = Model(
      subgraphs=[
        Subgraph(
          tensors=[weights],
          inputs=[input_t],
          outputs=[output_t],
          operators=[
            Operator(
              opcode=tflite.BuiltinOperator.FULLY_CONNECTED,
              inputs=[input_t, weights],
              outputs=[output_t],
            )
          ],
        )
      ]
    )

    fb = model.build()
    fb_model = tflite.ModelT.InitFromPackedBuf(fb, 0)
    fb_sg = fb_model.subgraphs[0]

    # Verify inputs/outputs are set (as tensor indices)
    self.assertEqual(len(fb_sg.inputs), 1)
    self.assertEqual(len(fb_sg.outputs), 1)

    # Verify indices point to correct tensors
    input_idx = fb_sg.inputs[0]
    output_idx = fb_sg.outputs[0]
    self.assertEqual(fb_sg.tensors[input_idx].name, b"input")
    self.assertEqual(fb_sg.tensors[output_idx].name, b"output")

  def test_subgraph_inputs_outputs_loopback(self):
    """Verify inputs/outputs survive read/build loopback."""
    input_t = Tensor(shape=(1, 4), dtype=tflite.TensorType.INT8, name="input")
    output_t = Tensor(shape=(1, 4), dtype=tflite.TensorType.INT8, name="output")
    weights = Tensor(
      shape=(4, 4),
      dtype=tflite.TensorType.INT8,
      data=np.array([[1, 2, 3, 4]] * 4, dtype=np.int8),
      name="weights",
    )

    model = Model(
      subgraphs=[
        Subgraph(
          tensors=[weights],
          inputs=[input_t],
          outputs=[output_t],
          operators=[
            Operator(
              opcode=tflite.BuiltinOperator.FULLY_CONNECTED,
              inputs=[input_t, weights],
              outputs=[output_t],
            )
          ],
        )
      ]
    )

    fb = model.build()
    loopback = model_editor.read(fb)
    sg = loopback.subgraphs[0]

    # Verify high-level inputs/outputs are populated
    self.assertEqual(len(sg.inputs), 1)
    self.assertEqual(len(sg.outputs), 1)
    self.assertEqual(sg.inputs[0].name, "input")
    self.assertEqual(sg.outputs[0].name, "output")

  def test_tensor_by_name_not_found_raises(self):
    """tensor_by_name raises KeyError when name not found."""
    model = Model(
      subgraphs=[
        Subgraph(
          tensors=[
            Tensor(shape=(4,), dtype=tflite.TensorType.INT8, name="exists")
          ]
        )
      ]
    )

    with self.assertRaises(KeyError):
      model.subgraphs[0].tensor_by_name("nonexistent")

  def test_consumers_of(self):
    """consumers_of finds the operators reading a tensor, in order."""
    shared = Tensor(
      shape=(4, 4),
      dtype=tflite.TensorType.INT8,
      data=np.ones((4, 4), dtype=np.int8),
      name="shared",
    )
    input1 = Tensor(shape=(1, 4), dtype=tflite.TensorType.INT8, name="input1")
    input2 = Tensor(shape=(1, 4), dtype=tflite.TensorType.INT8, name="input2")
    output1 = Tensor(shape=(1, 4), dtype=tflite.TensorType.INT8, name="output1")
    output2 = Tensor(shape=(1, 4), dtype=tflite.TensorType.INT8, name="output2")

    fc1 = Operator(
      opcode=tflite.BuiltinOperator.FULLY_CONNECTED,
      inputs=[input1, shared],
      outputs=[output1],
    )
    only_produces = Operator(
      opcode=tflite.BuiltinOperator.RESHAPE,
      inputs=[output1],
      outputs=[output2],
    )
    fc2 = Operator(
      opcode=tflite.BuiltinOperator.FULLY_CONNECTED,
      inputs=[output2, shared],
      outputs=[Tensor(shape=(1, 4), dtype=tflite.TensorType.INT8)],
    )
    sg = Subgraph(
      tensors=[shared],
      operators=[fc1, only_produces, fc2],
      inputs=[input1, input2],
    )

    self.assertEqual(sg.consumers_of(shared), [fc1, fc2])
    self.assertEqual(sg.consumers_of(input1), [fc1])
    self.assertEqual(sg.consumers_of(input2), [])


class TestTensorCopy(unittest.TestCase):
  """Tests for Tensor.copy()."""

  def _original(self):
    return Tensor(
      shape=(2, 2),
      dtype=tflite.TensorType.INT8,
      data=np.array([[1, 2], [3, 4]], dtype=np.int8),
      name="original",
      quantization=model_editor.Quantization(scales=0.5, zero_points=0),
    )

  def test_copy_shares_buffer(self):
    """The copy references the same Buffer object as the original."""
    original = self._original()
    duplicate = original.copy()

    self.assertIsNot(duplicate, original)
    self.assertIs(duplicate.buffer, original.buffer)

  def test_copy_is_independent(self):
    """Mutating the copy leaves the original untouched."""
    original = self._original()
    duplicate = original.copy(name="duplicate")
    self.assertEqual(duplicate.quantization, original.quantization)

    duplicate.shape = (4,)
    duplicate.dtype = tflite.TensorType.UINT8
    duplicate.quantization.scales = 2.0

    self.assertEqual(duplicate.name, "duplicate")
    self.assertEqual(original.name, "original")
    self.assertEqual(original.shape, (2, 2))
    self.assertEqual(original.dtype, tflite.TensorType.INT8)
    self.assertEqual(original.quantization.scales, 0.5)


class TestTensorEqual(unittest.TestCase):
  """Tests for Tensor.equal()."""

  def _original(self):
    return Tensor(
      shape=(2, 2),
      dtype=tflite.TensorType.INT8,
      data=np.array([[1, 2], [3, 4]], dtype=np.int8),
      name="original",
      quantization=model_editor.Quantization(scales=0.5, zero_points=0),
    )

  def test_copy_equals_original(self):
    """A copy sharing the original's buffer compares equal."""
    original = self._original()
    self.assertTrue(original.copy().equal(original))

  def test_any_field_differing_is_unequal(self):
    """A difference in any field, wrapper-managed or not, is unequal."""
    original = self._original()

    renamed = original.copy(name="renamed")
    self.assertFalse(renamed.equal(original))

    requantized = original.copy()
    requantized.quantization.scales = 2.0
    self.assertFalse(requantized.equal(original))

    dataless = original.copy()
    dataless.buffer = None
    self.assertFalse(dataless.equal(original))

    # Buffers compare by identity: equal bytes in a distinct Buffer
    # still make a structurally different model
    rebuffered = original.copy()
    rebuffered.buffer = model_editor.Buffer(data=original.buffer.data)
    self.assertFalse(rebuffered.equal(original))

    variable = original.copy()
    variable._fb.isVariable = True
    self.assertFalse(variable.equal(original))

  def test_backing_quantization_details_excluded(self):
    """Quantization held only by the backing TensorT does not
    participate.

    equal() compares quantization at the wrapper level, where scale,
    zero point, and axis live; min, max, and details carried only by
    the backing TensorT are excluded by design.
    """
    scratch = Model(subgraphs=[Subgraph(tensors=[self._original()])])
    fb = bytes(scratch.build())
    t1 = model_editor.read(fb).subgraphs[0].tensor_by_name("original")

    t2 = t1.copy()
    t2._fb.quantization.min = [-1.0]

    self.assertTrue(t1.equal(t2))


class TestDedupeBuffers(unittest.TestCase):
  """Tests for dedupe_buffers()."""

  @staticmethod
  def _constant(name, values):
    return Tensor(
      shape=(4,),
      dtype=tflite.TensorType.INT8,
      data=np.array(values, dtype=np.int8),
      name=name,
    )

  def test_merges_identical_buffers_across_subgraphs(self):
    """Byte-identical buffers converge on one canonical Buffer."""
    c1 = self._constant("c1", [1, 2, 3, 4])
    c2 = self._constant("c2", [1, 2, 3, 4])
    model = Model(
      subgraphs=[
        Subgraph(tensors=[c1]),
        Subgraph(tensors=[c2]),
      ]
    )
    self.assertIsNot(c1.buffer, c2.buffer)

    model_editor.dedupe_buffers(model)

    self.assertIs(c2.buffer, c1.buffer)

    # The compiled model carries one buffer for both tensors, plus the
    # conventional empty buffer 0
    fb_model = tflite.ModelT.InitFromPackedBuf(bytes(model.build()), 0)
    self.assertEqual(len(fb_model.buffers), 2)

  def test_leaves_distinct_and_variable_buffers(self):
    """Differing contents never merge; variable tensors never alias."""
    c1 = self._constant("c1", [1, 2, 3, 4])
    c2 = self._constant("c2", [5, 6, 7, 8])
    variable = self._constant("v", [1, 2, 3, 4])
    variable._fb.isVariable = True
    model = Model(subgraphs=[Subgraph(tensors=[c1, c2, variable])])

    model_editor.dedupe_buffers(model)

    self.assertIsNot(c2.buffer, c1.buffer)
    self.assertIsNot(variable.buffer, c1.buffer)

  def test_reaches_inline_tensors(self):
    """Tensors on operators, absent from the tensor list, participate."""
    listed = self._constant("listed", [1, 2, 3, 4])
    inline = self._constant("inline", [1, 2, 3, 4])
    output_t = Tensor(shape=(4,), dtype=tflite.TensorType.INT8, name="out")
    model = Model(
      subgraphs=[
        Subgraph(
          tensors=[listed],
          operators=[
            Operator(
              opcode=tflite.BuiltinOperator.ADD,
              inputs=[listed, inline],
              outputs=[output_t],
            )
          ],
          outputs=[output_t],
        )
      ]
    )

    model_editor.dedupe_buffers(model)

    self.assertIs(inline.buffer, listed.buffer)


class TestPruneBuffers(unittest.TestCase):
  """Tests for prune_buffers()."""

  @staticmethod
  def _read_model_with_two_constants(metadata=None):
    c1 = Tensor(
      shape=(4,),
      dtype=tflite.TensorType.INT8,
      data=np.array([1, 2, 3, 4], dtype=np.int8),
      name="c1",
    )
    c2 = Tensor(
      shape=(4,),
      dtype=tflite.TensorType.INT8,
      data=np.array([5, 6, 7, 8], dtype=np.int8),
      name="c2",
    )
    scratch = Model(subgraphs=[Subgraph(tensors=[c1, c2])], metadata=metadata)
    return model_editor.read(bytes(scratch.build()))

  def test_drops_unreferenced_buffers(self):
    """Orphaned buffers vanish; surviving data and indices stay right."""
    model = self._read_model_with_two_constants()
    self.assertEqual(len(model.buffers), 3)
    sg = model.subgraphs[0]

    # Orphan c1's buffer by repointing the tensor at c2's. The
    # surviving buffer then changes position, exercising renumbering.
    sg.tensor_by_name("c1").buffer = sg.tensor_by_name("c2").buffer

    model_editor.prune_buffers(model)

    self.assertEqual(len(model.buffers), 2)
    roundtrip = model_editor.read(bytes(model.build()))
    rt_sg = roundtrip.subgraphs[0]
    np.testing.assert_array_equal(
      rt_sg.tensor_by_name("c1").array, [5, 6, 7, 8]
    )
    np.testing.assert_array_equal(
      rt_sg.tensor_by_name("c2").array, [5, 6, 7, 8]
    )

  def test_keeps_referenced_buffers(self):
    """With every buffer referenced, pruning removes nothing."""
    model = self._read_model_with_two_constants()
    count_before = len(model.buffers)

    model_editor.prune_buffers(model)

    self.assertEqual(len(model.buffers), count_before)

  def test_metadata_survives_pruning(self):
    """Pruning leaves the metadata intact."""
    model = self._read_model_with_two_constants(metadata={"m": b"payload"})
    sg = model.subgraphs[0]
    before = len(model.buffers)

    # Orphan c1's buffer by repointing the tensor at c2's, so pruning
    # drops a tensor buffer and renumbers the buffers that survive.
    sg.tensor_by_name("c1").buffer = sg.tensor_by_name("c2").buffer

    model_editor.prune_buffers(model)
    self.assertLess(len(model.buffers), before)

    roundtrip = model_editor.read(bytes(model.build()))
    self.assertEqual(roundtrip.metadata["m"], b"payload")

  def test_noop_on_scratch_model(self):
    """A from-scratch model has no buffer list to prune."""
    c1 = Tensor(
      shape=(4,),
      dtype=tflite.TensorType.INT8,
      data=np.array([1, 2, 3, 4], dtype=np.int8),
      name="c1",
    )
    model = Model(subgraphs=[Subgraph(tensors=[c1])])

    model_editor.prune_buffers(model)

    roundtrip = model_editor.read(bytes(model.build()))
    np.testing.assert_array_equal(
      roundtrip.subgraphs[0].tensor_by_name("c1").array, [1, 2, 3, 4]
    )


class TestReadEdgeCases(unittest.TestCase):
  """Test model_editor.read() with edge cases from real-world models.

  These tests construct models using the low-level TFLite schema to create
  edge cases that may not be producible via model_editor.build(), but can
  appear in models from other sources (e.g., TFLite converter).
  """

  def test_read_scalar_tensor(self):
    """Verify read() handles tensors with None shape (scalars).

    Some TFLite models have scalar tensors where shape is None rather than
    an empty list. This can occur with constant scalars produced by certain
    converters.
    """
    # Build a minimal model with a scalar tensor (shape=None)
    model_t = tflite.ModelT()
    model_t.version = 3

    # Buffer 0 is always empty, buffer 1 holds scalar data
    buf0 = tflite.BufferT()
    buf0.data = []
    buf1 = tflite.BufferT()
    buf1.data = [42]  # Single byte scalar value

    model_t.buffers = [buf0, buf1]

    # Create operator code
    opcode = tflite.OperatorCodeT()
    opcode.builtinCode = tflite.BuiltinOperator.ADD
    model_t.operatorCodes = [opcode]

    # Create subgraph with scalar tensor
    sg = tflite.SubGraphT()

    # Tensor with shape=None (scalar)
    scalar_tensor = tflite.TensorT()
    scalar_tensor.name = b"scalar"
    scalar_tensor.type = tflite.TensorType.INT8
    scalar_tensor.buffer = 1
    scalar_tensor.shape = None  # This is the edge case

    # Normal tensor for comparison
    normal_tensor = tflite.TensorT()
    normal_tensor.name = b"normal"
    normal_tensor.type = tflite.TensorType.INT8
    normal_tensor.buffer = 0
    normal_tensor.shape = [1, 4]

    sg.tensors = [scalar_tensor, normal_tensor]
    sg.inputs = [1]
    sg.outputs = [1]
    sg.operators = []

    model_t.subgraphs = [sg]

    # Build and read
    fb = _pack_model(model_t)
    model = model_editor.read(fb)

    # Verify scalar tensor was read with empty shape tuple
    self.assertEqual(model.subgraphs[0].tensors[0].shape, ())
    self.assertEqual(model.subgraphs[0].tensors[0].name, "scalar")

    # Verify normal tensor shape is preserved
    self.assertEqual(model.subgraphs[0].tensors[1].shape, (1, 4))

  def test_read_shape_is_python_ints(self):
    """Verify a read tensor's shape has Python ints, not numpy integers."""
    weights = model_editor.Tensor(
      shape=(2, 3),
      dtype=tflite.TensorType.INT8,
      data=np.zeros((2, 3), dtype=np.int8),
    )
    model = model_editor.Model(
      subgraphs=[model_editor.Subgraph(tensors=[weights])]
    )

    shape = model_editor.read(model.build()).subgraphs[0].tensors[0].shape

    self.assertEqual(repr(shape), "(2, 3)")

  def test_read_operator_with_empty_inputs(self):
    """Verify read() handles operators with None inputs/outputs.

    Some operators (e.g., certain control flow or custom ops) may have
    empty input or output lists represented as None in the flatbuffer.
    """
    model_t = tflite.ModelT()
    model_t.version = 3

    buf0 = tflite.BufferT()
    buf0.data = []
    model_t.buffers = [buf0]

    # Custom op that might have unusual input/output patterns
    opcode = tflite.OperatorCodeT()
    opcode.builtinCode = tflite.BuiltinOperator.CUSTOM
    opcode.customCode = b"NoInputOp"
    model_t.operatorCodes = [opcode]

    sg = tflite.SubGraphT()

    # Single output tensor
    output_tensor = tflite.TensorT()
    output_tensor.name = b"output"
    output_tensor.type = tflite.TensorType.INT8
    output_tensor.buffer = 0
    output_tensor.shape = [1]

    sg.tensors = [output_tensor]
    sg.inputs = []
    sg.outputs = [0]

    # Operator with None inputs (edge case)
    op = tflite.OperatorT()
    op.opcodeIndex = 0
    op.inputs = None  # This is the edge case
    op.outputs = [0]

    sg.operators = [op]
    model_t.subgraphs = [sg]

    # Build and read
    fb = _pack_model(model_t)
    model = model_editor.read(fb)

    # Verify operator was read with empty inputs list
    self.assertEqual(len(model.subgraphs[0].operators), 1)
    self.assertEqual(model.subgraphs[0].operators[0].inputs, [])
    self.assertEqual(len(model.subgraphs[0].operators[0].outputs), 1)

  def test_read_operator_with_empty_outputs(self):
    """Verify read() handles operators with None outputs.

    Similar to empty inputs, some operators may have None outputs.
    """
    model_t = tflite.ModelT()
    model_t.version = 3

    buf0 = tflite.BufferT()
    buf0.data = []
    model_t.buffers = [buf0]

    opcode = tflite.OperatorCodeT()
    opcode.builtinCode = tflite.BuiltinOperator.CUSTOM
    opcode.customCode = b"NoOutputOp"
    model_t.operatorCodes = [opcode]

    sg = tflite.SubGraphT()

    input_tensor = tflite.TensorT()
    input_tensor.name = b"input"
    input_tensor.type = tflite.TensorType.INT8
    input_tensor.buffer = 0
    input_tensor.shape = [1]

    sg.tensors = [input_tensor]
    sg.inputs = [0]
    sg.outputs = []

    # Operator with None outputs (edge case)
    op = tflite.OperatorT()
    op.opcodeIndex = 0
    op.inputs = [0]
    op.outputs = None  # This is the edge case

    sg.operators = [op]
    model_t.subgraphs = [sg]

    fb = _pack_model(model_t)
    model = model_editor.read(fb)

    self.assertEqual(len(model.subgraphs[0].operators), 1)
    self.assertEqual(len(model.subgraphs[0].operators[0].inputs), 1)
    self.assertEqual(model.subgraphs[0].operators[0].outputs, [])

  def test_read_absent_vectors(self):
    """read() takes an absent vector as empty, as the C++ object API
    leaves out empty vectors."""
    model_t = tflite.ModelT()
    model_t.version = 3
    model_t.subgraphs = [tflite.SubGraphT()]
    model = model_editor.read(_pack_model(model_t))
    self.assertEqual(len(model.buffers), 0)
    self.assertEqual(model.operator_codes, [])
    self.assertEqual(model.subgraphs[0].tensors, [])
    self.assertEqual(model.subgraphs[0].operators, [])

    # A model with no subgraphs at all.
    model_t.subgraphs = None
    self.assertEqual(model_editor.read(_pack_model(model_t)).subgraphs, [])

  def test_int64_tensor(self):
    """Verify INT64 tensors are correctly handled."""
    model_t = tflite.ModelT()
    model_t.version = 3

    buf0 = tflite.BufferT()
    buf0.data = []
    buf1 = tflite.BufferT()
    # INT64 data: [1, 2, 3, 4] as little-endian 8-byte values
    int64_data = np.array([1, 2, 3, 4], dtype=np.int64)
    buf1.data = list(int64_data.tobytes())

    model_t.buffers = [buf0, buf1]

    opcode = tflite.OperatorCodeT()
    opcode.builtinCode = tflite.BuiltinOperator.ADD
    model_t.operatorCodes = [opcode]

    sg = tflite.SubGraphT()
    tensor = tflite.TensorT()
    tensor.name = b"int64_tensor"
    tensor.type = tflite.TensorType.INT64
    tensor.buffer = 1
    tensor.shape = [4]

    sg.tensors = [tensor]
    sg.inputs = [0]
    sg.outputs = [0]
    sg.operators = []
    model_t.subgraphs = [sg]

    fb = _pack_model(model_t)
    model = model_editor.read(fb)

    t = model.subgraphs[0].tensors[0]
    self.assertEqual(t.dtype, tflite.TensorType.INT64)
    np.testing.assert_array_equal(t.array, int64_data)


def _fully_connected_model_t(op_inputs: list[int]) -> tflite.ModelT:
  """Build a fully-connected model whose operator reads op_inputs.

  Subgraph tensors, by index:
      0: input
      1: weights
      2: output

  Args:
      op_inputs: Indices written verbatim to the operator's input
          vector, negative values included.

  Returns:
      An unpacked model, for _pack_model to serialize.
  """
  model_t = tflite.ModelT()
  model_t.version = 3

  empty = tflite.BufferT()
  empty.data = []
  weights_buffer = tflite.BufferT()
  weights_buffer.data = list(np.ones((4, 4), dtype=np.int8).tobytes())
  model_t.buffers = [empty, weights_buffer]

  opcode = tflite.OperatorCodeT()
  opcode.builtinCode = tflite.BuiltinOperator.FULLY_CONNECTED
  model_t.operatorCodes = [opcode]

  def tensor(name, shape, buffer):
    t = tflite.TensorT()
    t.name = name.encode()
    t.type = tflite.TensorType.INT8
    t.shape = shape
    t.buffer = buffer
    return t

  sg = tflite.SubGraphT()
  sg.tensors = [
    tensor("input", [1, 4], 0),
    tensor("weights", [4, 4], 1),
    tensor("output", [1, 4], 0),
  ]
  sg.inputs = [0]
  sg.outputs = [2]

  op = tflite.OperatorT()
  op.opcodeIndex = 0
  op.inputs = op_inputs
  op.outputs = [2]
  sg.operators = [op]

  model_t.subgraphs = [sg]
  return model_t


class TestOptionalInputs(unittest.TestCase):
  """Test operators with an absent optional input.

  The schema marks an absent optional input with an index of -1. A
  fully-connected operator uses that index when it has no bias.
  """

  def _read_model_without_bias(self) -> Model:
    """Read a fully-connected model whose bias input is absent."""
    return model_editor.read(_pack_model(_fully_connected_model_t([0, 1, -1])))

  def _build_model_without_bias(self) -> Model:
    """Build a fully-connected model whose bias input is absent."""
    input_t = Tensor(shape=(1, 4), dtype=tflite.TensorType.INT8, name="input")
    weights = Tensor(
      shape=(4, 4),
      dtype=tflite.TensorType.INT8,
      data=np.ones((4, 4), dtype=np.int8),
      name="weights",
    )
    output = Tensor(shape=(1, 4), dtype=tflite.TensorType.INT8, name="output")
    return Model(
      subgraphs=[
        Subgraph(
          operators=[
            Operator(
              opcode=tflite.BuiltinOperator.FULLY_CONNECTED,
              inputs=[input_t, weights, None],
              outputs=[output],
            )
          ],
          inputs=[input_t],
          outputs=[output],
        )
      ]
    )

  def test_read_marks_absent_input(self):
    """Verify read() maps an operator input index of -1 to None."""
    model = self._read_model_without_bias()
    self.assertIsNone(model.subgraphs[0].operators[0].inputs[2])

  def test_build_preserves_absent_input(self):
    """Verify reading and building a model keeps the input absent."""
    model = self._read_model_without_bias()
    rebuilt_t = tflite.ModelT.InitFromPackedBuf(model.build(), 0)
    self.assertEqual(
      list(rebuilt_t.subgraphs[0].operators[0].inputs), [0, 1, -1]
    )

  def test_read_rejects_input_index_below_minus_one(self):
    """Verify read() rejects input indices less than -1."""
    with self.assertRaises(ValueError):
      model_editor.read(_pack_model(_fully_connected_model_t([0, 1, -2])))

  def test_consumers_of_skips_absent_input(self):
    """Verify an absent input does not make its operator a consumer."""
    subgraph = self._read_model_without_bias().subgraphs[0]
    self.assertEqual(subgraph.consumers_of(subgraph.tensors[-1]), [])

  def test_iter_tensors_skips_absent_input(self):
    """Verify iter_tensors yields nothing for an absent input."""
    model = self._build_model_without_bias()
    self.assertNotIn(None, list(model_editor.iter_tensors(model)))

  def test_dedupe_and_prune_keep_absent_input(self):
    """Verify deduplicating and pruning buffers leave an input absent."""
    model = self._read_model_without_bias()
    model_editor.dedupe_buffers(model)
    model_editor.prune_buffers(model)
    rebuilt_t = tflite.ModelT.InitFromPackedBuf(model.build(), 0)
    self.assertEqual(
      list(rebuilt_t.subgraphs[0].operators[0].inputs), [0, 1, -1]
    )


class TestOperatorOptions(unittest.TestCase):
  """Test the Operator.options API."""

  def _one_op_model(self, opcode, options) -> Model:
    """Return a model with one operator."""
    return Model(
      subgraphs=[Subgraph(operators=[Operator(opcode=opcode, options=options)])]
    )

  def _packed_op(self, model: Model) -> tflite.OperatorT:
    """Build model and unpack its operator."""
    fb = model.build()
    return tflite.ModelT.InitFromPackedBuf(fb, 0).subgraphs[0].operators[0]

  def test_constructor_sets_options(self):
    """The constructor packs options and their tag."""
    op_t = self._packed_op(
      self._one_op_model(
        tflite.BuiltinOperator.CONV_2D,
        tflite.Conv2DOptionsT(padding=tflite.Padding.SAME, strideW=2),
      )
    )
    self.assertEqual(
      op_t.builtinOptionsType, tflite.BuiltinOptions.Conv2DOptions
    )
    self.assertEqual(op_t.builtinOptions.strideW, 2)
    self.assertEqual(op_t.builtinOptions2Type, 0)
    self.assertIsNone(op_t.builtinOptions2)

  def test_constructor_sets_options_in_union_2(self):
    """Options from the second union pack there."""
    op_t = self._packed_op(
      self._one_op_model(
        tflite.BuiltinOperator.STABLEHLO_CONCATENATE,
        tflite.StablehloConcatenateOptionsT(dimension=3),
      )
    )
    self.assertEqual(
      op_t.builtinOptions2Type,
      tflite.BuiltinOptions2.StablehloConcatenateOptions,
    )
    self.assertEqual(op_t.builtinOptions2.dimension, 3)
    self.assertEqual(op_t.builtinOptionsType, 0)
    self.assertIsNone(op_t.builtinOptions)

  def test_read_returns_live_options(self):
    """Edits to options after read() reach build()."""
    model = self._one_op_model(
      tflite.BuiltinOperator.CONV_2D, tflite.Conv2DOptionsT(strideW=1)
    )
    loopback = model_editor.read(bytes(model.build()))
    op = loopback.subgraphs[0].operators[0]
    self.assertIsInstance(op.options, tflite.Conv2DOptionsT)
    self.assertEqual(op.options.strideW, 1)

    op.options.strideW = 5
    op_t = self._packed_op(loopback)
    self.assertEqual(op_t.builtinOptions.strideW, 5)

  def test_assigning_none_clears_options(self):
    """Assigning None removes options and the tag."""
    model = self._one_op_model(
      tflite.BuiltinOperator.CONV_2D, tflite.Conv2DOptionsT()
    )
    model.subgraphs[0].operators[0].options = None
    op_t = self._packed_op(model)
    self.assertEqual(op_t.builtinOptionsType, 0)
    self.assertIsNone(op_t.builtinOptions)

  def test_reassignment_switches_unions(self):
    """Assigning to the other union clears the first."""
    model = self._one_op_model(
      tflite.BuiltinOperator.CONV_2D, tflite.Conv2DOptionsT()
    )
    op = model.subgraphs[0].operators[0]
    op.options = tflite.StablehloConcatenateOptionsT(dimension=1)
    op_t = self._packed_op(model)
    self.assertEqual(op_t.builtinOptionsType, 0)
    self.assertIsNone(op_t.builtinOptions)
    self.assertEqual(
      op_t.builtinOptions2Type,
      tflite.BuiltinOptions2.StablehloConcatenateOptions,
    )
    self.assertEqual(op_t.builtinOptions2.dimension, 1)

  def test_rejects_object_outside_unions(self):
    """An object from neither union raises ValueError."""
    op = Operator(opcode=tflite.BuiltinOperator.CONV_2D)
    with self.assertRaises(ValueError):
      op.options = tflite.TensorT()

  def test_rejects_read_only_options_class(self):
    """A read-only options class raises ValueError."""
    op = Operator(opcode=tflite.BuiltinOperator.CONV_2D)
    with self.assertRaises(ValueError):
      op.options = tflite.Conv2DOptions()


class TestMalformedIndices(unittest.TestCase):
  """Test read() on negative indices which the schema does not define.

  Only an operator's inputs can be -1.
  """

  def test_read_rejects_negative_operator_output(self):
    """Verify read() rejects a negative operator output index."""
    model_t = _fully_connected_model_t([0, 1, -1])
    model_t.subgraphs[0].operators[0].outputs = [-1]
    with self.assertRaises(ValueError):
      model_editor.read(_pack_model(model_t))

  def test_read_rejects_negative_subgraph_input(self):
    """Verify read() rejects a negative subgraph input index."""
    model_t = _fully_connected_model_t([0, 1, -1])
    model_t.subgraphs[0].inputs = [-1]
    with self.assertRaises(ValueError):
      model_editor.read(_pack_model(model_t))

  def test_read_rejects_negative_subgraph_output(self):
    """Verify read() rejects a negative subgraph output index."""
    model_t = _fully_connected_model_t([0, 1, -1])
    model_t.subgraphs[0].outputs = [-1]
    with self.assertRaises(ValueError):
      model_editor.read(_pack_model(model_t))


class TestFieldPreservation(unittest.TestCase):
  """Test that schema fields are preserved during read-modify-write.

  These tests verify that fields not explicitly handled by model_editor
  are still preserved when reading a model, modifying it, and writing
  it back. This catches regressions where adding wrapper classes might
  accidentally drop fields.
  """

  def _create_base_model(self):
    """Create a minimal valid model for testing."""
    model_t = tflite.ModelT()
    model_t.version = 3
    model_t.description = b"test"

    buf0 = tflite.BufferT()
    buf0.data = []
    buf1 = tflite.BufferT()
    buf1.data = [1, 2, 3, 4]
    model_t.buffers = [buf0, buf1]

    opcode = tflite.OperatorCodeT()
    opcode.builtinCode = tflite.BuiltinOperator.ADD
    model_t.operatorCodes = [opcode]

    sg = tflite.SubGraphT()

    t0 = tflite.TensorT()
    t0.name = b"input"
    t0.type = tflite.TensorType.INT8
    t0.buffer = 1
    t0.shape = [4]

    t1 = tflite.TensorT()
    t1.name = b"output"
    t1.type = tflite.TensorType.INT8
    t1.buffer = 0
    t1.shape = [4]

    sg.tensors = [t0, t1]
    sg.inputs = [0]
    sg.outputs = [1]

    op = tflite.OperatorT()
    op.opcodeIndex = 0
    op.inputs = [0]
    op.outputs = [1]
    sg.operators = [op]

    model_t.subgraphs = [sg]
    return model_t

  def test_tensor_is_variable_preserved(self):
    """Verify Tensor.isVariable is preserved through read-modify-write."""
    model_t = self._create_base_model()
    model_t.subgraphs[0].tensors[0].isVariable = True

    fb = _pack_model(model_t)

    # Read, modify, write
    model = model_editor.read(fb)
    model.description = "modified"
    fb2 = model.build()

    # Verify field preserved
    model_t2 = tflite.ModelT.InitFromPackedBuf(fb2, 0)
    self.assertTrue(model_t2.subgraphs[0].tensors[0].isVariable)

  def test_tensor_copy_preserves_fields(self):
    """Verify Tensor.copy() preserves fields model_editor doesn't manage."""
    model_t = self._create_base_model()
    model_t.subgraphs[0].tensors[0].isVariable = True

    fb = _pack_model(model_t)

    model = model_editor.read(fb)
    sg = model.subgraphs[0]
    duplicate = sg.tensors[0].copy(name="copy")
    sg.tensors.append(duplicate)
    fb2 = model.build()

    model_t2 = tflite.ModelT.InitFromPackedBuf(fb2, 0)
    tensors = model_t2.subgraphs[0].tensors
    self.assertEqual(tensors[-1].name, b"copy")
    self.assertTrue(tensors[-1].isVariable)
    self.assertEqual(tensors[-1].buffer, tensors[0].buffer)

  def test_tensor_shape_signature_preserved(self):
    """Verify Tensor.shapeSignature is preserved through read-modify-write."""
    model_t = self._create_base_model()
    model_t.subgraphs[0].tensors[0].shapeSignature = [-1, 4]

    fb = _pack_model(model_t)

    model = model_editor.read(fb)
    model.description = "modified"
    fb2 = model.build()

    model_t2 = tflite.ModelT.InitFromPackedBuf(fb2, 0)
    self.assertEqual(
      list(model_t2.subgraphs[0].tensors[0].shapeSignature), [-1, 4]
    )

  def test_operator_builtin_options_preserved(self):
    """Verify Operator.builtinOptions is preserved through read-modify-write."""
    model_t = self._create_base_model()

    # Use ADD operator with AddOptions (must also set builtinOptionsType for union)
    add_options = tflite.AddOptionsT()
    add_options.fusedActivationFunction = tflite.ActivationFunctionType.RELU
    model_t.subgraphs[0].operators[0].builtinOptions = add_options
    model_t.subgraphs[0].operators[
      0
    ].builtinOptionsType = tflite.BuiltinOptions.AddOptions

    fb = _pack_model(model_t)

    model = model_editor.read(fb)
    model.description = "modified"
    fb2 = model.build()

    model_t2 = tflite.ModelT.InitFromPackedBuf(fb2, 0)
    self.assertIsNotNone(model_t2.subgraphs[0].operators[0].builtinOptions)
    self.assertEqual(
      model_t2.subgraphs[0].operators[0].builtinOptions.fusedActivationFunction,
      tflite.ActivationFunctionType.RELU,
    )

  def test_operator_custom_options_preserved(self):
    """Verify Operator.customOptions is preserved through read-modify-write."""
    model_t = self._create_base_model()
    model_t.subgraphs[0].operators[0].customOptions = [0xDE, 0xAD, 0xBE, 0xEF]

    fb = _pack_model(model_t)

    model = model_editor.read(fb)
    model.description = "modified"
    fb2 = model.build()

    model_t2 = tflite.ModelT.InitFromPackedBuf(fb2, 0)
    self.assertEqual(
      list(model_t2.subgraphs[0].operators[0].customOptions),
      [0xDE, 0xAD, 0xBE, 0xEF],
    )

  def test_operator_intermediates_preserved(self):
    """Verify Operator.intermediates is preserved through read-modify-write."""
    model_t = self._create_base_model()
    model_t.subgraphs[0].operators[0].intermediates = [0, 1]

    fb = _pack_model(model_t)

    model = model_editor.read(fb)
    model.description = "modified"
    fb2 = model.build()

    model_t2 = tflite.ModelT.InitFromPackedBuf(fb2, 0)
    self.assertEqual(
      list(model_t2.subgraphs[0].operators[0].intermediates), [0, 1]
    )

  def test_operator_debug_metadata_index_preserved(self):
    """Verify Operator.debugMetadataIndex is preserved through read-modify-write."""
    model_t = self._create_base_model()
    model_t.subgraphs[0].operators[0].debugMetadataIndex = 7

    fb = _pack_model(model_t)

    model = model_editor.read(fb)
    model.description = "modified"
    fb2 = model.build()

    model_t2 = tflite.ModelT.InitFromPackedBuf(fb2, 0)
    self.assertEqual(model_t2.subgraphs[0].operators[0].debugMetadataIndex, 7)

  def test_operator_code_deprecated_builtin_code_preserved(self):
    """Verify OperatorCode.deprecatedBuiltinCode is preserved."""
    model_t = self._create_base_model()
    # Set deprecated code to a value different from the new builtin code
    model_t.operatorCodes[0].deprecatedBuiltinCode = 42

    fb = _pack_model(model_t)

    model = model_editor.read(fb)
    model.description = "modified"
    fb2 = model.build()

    model_t2 = tflite.ModelT.InitFromPackedBuf(fb2, 0)
    self.assertEqual(model_t2.operatorCodes[0].deprecatedBuiltinCode, 42)

  def test_subgraph_debug_metadata_index_preserved(self):
    """Verify SubGraph.debugMetadataIndex is preserved."""
    model_t = self._create_base_model()
    model_t.subgraphs[0].debugMetadataIndex = 5

    fb = _pack_model(model_t)

    model = model_editor.read(fb)
    model.description = "modified"
    fb2 = model.build()

    model_t2 = tflite.ModelT.InitFromPackedBuf(fb2, 0)
    self.assertEqual(model_t2.subgraphs[0].debugMetadataIndex, 5)

  def test_model_version_preserved(self):
    """Verify Model.version is preserved (not hardcoded to 3)."""
    model_t = self._create_base_model()
    model_t.version = 42

    fb = _pack_model(model_t)

    model = model_editor.read(fb)
    model.description = "modified"
    fb2 = model.build()

    model_t2 = tflite.ModelT.InitFromPackedBuf(fb2, 0)
    self.assertEqual(model_t2.version, 42)

  def test_model_signature_defs_preserved(self):
    """Verify Model.signatureDefs is preserved."""
    model_t = self._create_base_model()

    sig_def = tflite.SignatureDefT()
    sig_def.signatureKey = b"serving_default"
    sig_def.subgraphIndex = 0
    model_t.signatureDefs = [sig_def]

    fb = _pack_model(model_t)

    model = model_editor.read(fb)
    model.description = "modified"
    fb2 = model.build()

    model_t2 = tflite.ModelT.InitFromPackedBuf(fb2, 0)
    self.assertIsNotNone(model_t2.signatureDefs)
    self.assertEqual(len(model_t2.signatureDefs), 1)
    self.assertEqual(model_t2.signatureDefs[0].signatureKey, b"serving_default")

  def test_quantization_min_max_preserved(self):
    """Verify QuantizationParameters.min/max are preserved."""
    model_t = self._create_base_model()

    quant = tflite.QuantizationParametersT()
    quant.scale = [0.5]
    quant.zeroPoint = [128]
    quant.min = [0.0]
    quant.max = [1.0]
    model_t.subgraphs[0].tensors[0].quantization = quant

    fb = _pack_model(model_t)

    model = model_editor.read(fb)
    model.description = "modified"
    fb2 = model.build()

    model_t2 = tflite.ModelT.InitFromPackedBuf(fb2, 0)
    quant2 = model_t2.subgraphs[0].tensors[0].quantization
    self.assertIsNotNone(quant2)
    self.assertEqual(list(quant2.min), [0.0])
    self.assertEqual(list(quant2.max), [1.0])

  def test_tensor_sparsity_preserved(self):
    """Verify Tensor.sparsity is preserved through read-modify-write."""
    model_t = self._create_base_model()

    sparsity = tflite.SparsityParametersT()
    sparsity.traversalOrder = [0, 1]
    sparsity.blockMap = [0]
    model_t.subgraphs[0].tensors[0].sparsity = sparsity

    fb = _pack_model(model_t)

    model = model_editor.read(fb)
    model.description = "modified"
    fb2 = model.build()

    model_t2 = tflite.ModelT.InitFromPackedBuf(fb2, 0)
    sparsity2 = model_t2.subgraphs[0].tensors[0].sparsity
    self.assertIsNotNone(sparsity2)
    self.assertEqual(list(sparsity2.traversalOrder), [0, 1])
    self.assertEqual(list(sparsity2.blockMap), [0])

  def test_tensor_has_rank_preserved(self):
    """Verify Tensor.hasRank is preserved through read-modify-write."""
    model_t = self._create_base_model()
    model_t.subgraphs[0].tensors[0].hasRank = True

    fb = _pack_model(model_t)

    model = model_editor.read(fb)
    model.description = "modified"
    fb2 = model.build()

    model_t2 = tflite.ModelT.InitFromPackedBuf(fb2, 0)
    self.assertTrue(model_t2.subgraphs[0].tensors[0].hasRank)

  def test_operator_builtin_options_2_preserved(self):
    """Verify Operator.builtinOptions2 is preserved through read-modify-write."""
    model_t = self._create_base_model()

    options2 = tflite.StablehloConcatenateOptionsT()
    options2.dimension = 42
    model_t.subgraphs[0].operators[0].builtinOptions2 = options2
    model_t.subgraphs[0].operators[
      0
    ].builtinOptions2Type = tflite.BuiltinOptions2.StablehloConcatenateOptions

    fb = _pack_model(model_t)

    model = model_editor.read(fb)
    model.description = "modified"
    fb2 = model.build()

    model_t2 = tflite.ModelT.InitFromPackedBuf(fb2, 0)
    options2_out = model_t2.subgraphs[0].operators[0].builtinOptions2
    self.assertIsNotNone(options2_out)
    self.assertEqual(options2_out.dimension, 42)

  def test_quantization_axis_preserved(self):
    """Verify QuantizationParameters.quantizedDimension is preserved."""
    model_t = self._create_base_model()

    quant = tflite.QuantizationParametersT()
    quant.scale = [0.5, 0.25]
    quant.zeroPoint = [0, 0]
    quant.quantizedDimension = 1
    model_t.subgraphs[0].tensors[0].quantization = quant

    fb = _pack_model(model_t)

    model = model_editor.read(fb)
    model.description = "modified"
    fb2 = model.build()

    model_t2 = tflite.ModelT.InitFromPackedBuf(fb2, 0)
    quant2 = model_t2.subgraphs[0].tensors[0].quantization
    self.assertIsNotNone(quant2)
    self.assertEqual(quant2.quantizedDimension, 1)

  def test_quantization_zero_point_preserved(self):
    """Verify QuantizationParameters.zeroPoint is preserved."""
    model_t = self._create_base_model()

    quant = tflite.QuantizationParametersT()
    quant.scale = [0.5]
    quant.zeroPoint = [128]
    model_t.subgraphs[0].tensors[0].quantization = quant

    fb = _pack_model(model_t)

    model = model_editor.read(fb)
    model.description = "modified"
    fb2 = model.build()

    model_t2 = tflite.ModelT.InitFromPackedBuf(fb2, 0)
    quant2 = model_t2.subgraphs[0].tensors[0].quantization
    self.assertIsNotNone(quant2)
    self.assertEqual(list(quant2.zeroPoint), [128])

  def test_quantization_zero_point_not_expanded(self):
    """Single zeroPoint with multiple scales is preserved as-is.

    TFLite converter optimizes by storing single zeroPoint when all channels
    have the same zero point. This must be preserved, not expanded.
    """
    model_t = self._create_base_model()

    quant = tflite.QuantizationParametersT()
    quant.scale = [0.5, 0.25, 0.125, 0.0625]  # 4 scales
    quant.zeroPoint = [128]  # Single zero point (converter optimization)
    quant.quantizedDimension = 0
    model_t.subgraphs[0].tensors[0].quantization = quant

    fb = _pack_model(model_t)

    model = model_editor.read(fb)
    model.description = "modified"
    fb2 = model.build()

    model_t2 = tflite.ModelT.InitFromPackedBuf(fb2, 0)
    quant2 = model_t2.subgraphs[0].tensors[0].quantization
    self.assertIsNotNone(quant2)
    # Should still be single-element, not expanded to 4
    self.assertEqual(len(quant2.zeroPoint), 1)
    self.assertEqual(quant2.zeroPoint[0], 128)


class TestLegacyOperatorCodes(unittest.TestCase):
  """Tests for operator codes stored only in deprecated_builtin_code.

  A converter older than schema 3a writes the operator in the byte
  field deprecated_builtin_code and leaves builtin_code absent, so it
  reads as 0, the code of ADD.
  """

  def _legacy_model(self) -> bytes:
    """Builds FULLY_CONNECTED then SOFTMAX with legacy operator codes."""
    model = Model(
      subgraphs=[
        Subgraph(
          operators=[
            Operator(opcode=tflite.BuiltinOperator.FULLY_CONNECTED),
            Operator(opcode=tflite.BuiltinOperator.SOFTMAX),
          ]
        )
      ]
    )
    model_t = tflite.ModelT.InitFromPackedBuf(model.build(), 0)
    for code in model_t.operatorCodes:
      code.deprecatedBuiltinCode = code.builtinCode
      code.builtinCode = 0
    return _pack_model(model_t)

  @staticmethod
  def _builtin_codes(fb: bytes) -> list:
    """Returns each operator's code, resolved as TFLite resolves it."""
    model_t = tflite.ModelT.InitFromPackedBuf(fb, 0)
    codes = model_t.operatorCodes
    return [
      max(
        codes[op.opcodeIndex].builtinCode,
        codes[op.opcodeIndex].deprecatedBuiltinCode,
      )
      for op in model_t.subgraphs[0].operators
    ]

  def test_read_resolves_deprecated_code(self):
    model = model_editor.read(self._legacy_model())
    self.assertEqual(
      [op.opcode for op in model.subgraphs[0].operators],
      [tflite.BuiltinOperator.FULLY_CONNECTED, tflite.BuiltinOperator.SOFTMAX],
    )

  def test_round_trip_keeps_codes_distinct(self):
    """Each operator keeps its builtin code through read() and build()."""
    fb = self._legacy_model()
    rebuilt = model_editor.read(fb).build()
    self.assertEqual(self._builtin_codes(rebuilt), self._builtin_codes(fb))

  def test_read_resolves_code_above_placeholder(self):
    """A code too large for deprecated_builtin_code reads from
    builtin_code, not as the placeholder."""
    model = Model(
      subgraphs=[
        Subgraph(operators=[Operator(opcode=tflite.BuiltinOperator.DILATE)])
      ]
    )
    model = model_editor.read(model.build())
    self.assertEqual(
      model.subgraphs[0].operators[0].opcode, tflite.BuiltinOperator.DILATE
    )

  def test_set_builtin_code_replaces_deprecated_code(self):
    model = model_editor.read(self._legacy_model())
    code = model.operator_codes[0]
    code.builtin_code = tflite.BuiltinOperator.ADD
    self.assertEqual(code.builtin_code, tflite.BuiltinOperator.ADD)

  def test_new_code_fills_deprecated_field(self):
    """A built code fills both fields, as the converter does, so readers
    of either field agree."""
    model = Model(
      subgraphs=[
        Subgraph(
          operators=[
            Operator(opcode=tflite.BuiltinOperator.SOFTMAX),
            Operator(opcode=tflite.BuiltinOperator.DILATE),
          ]
        )
      ]
    )
    model_t = tflite.ModelT.InitFromPackedBuf(model.build(), 0)
    self.assertEqual(
      [
        (code.builtinCode, code.deprecatedBuiltinCode)
        for code in model_t.operatorCodes
      ],
      [
        (tflite.BuiltinOperator.SOFTMAX, tflite.BuiltinOperator.SOFTMAX),
        (
          tflite.BuiltinOperator.DILATE,
          tflite.BuiltinOperator.PLACEHOLDER_FOR_GREATER_OP_CODES,
        ),
      ],
    )


class TestOperatorName(unittest.TestCase):
  """Tests for naming an operator's kind as text."""

  def test_builtin_named_by_its_enumerator(self):
    op = model_editor.Operator(opcode=tflite.BuiltinOperator.PAD)
    self.assertEqual(op.opcode_name, "PAD")

  def test_custom_named_by_its_code(self):
    """A custom operator goes by its code, not by CUSTOM."""
    op = model_editor.Operator(
      opcode=tflite.BuiltinOperator.CUSTOM, custom_code="MyCustomOp"
    )
    self.assertEqual(op.opcode_name, "MyCustomOp")

  def test_unrecognized_code_falls_back_to_its_number(self):
    """A code from a newer schema still yields something printable."""
    op = model_editor.Operator(opcode=31337)
    self.assertIn("31337", op.opcode_name)


if __name__ == "__main__":
  unittest.main()
