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
"""Tests for reorder_ops."""

import unittest

import numpy as np

from tflite_micro.tensorflow.lite.micro.python import (
  schema_py_generated as tflite,
)
from tflite_micro.tensorflow.lite.micro.tools import model_editor
from tflite_micro.tensorflow.lite.micro.tools import reorder_ops
from tflite_micro.tensorflow.lite.micro.tools.model_editor import (
  Model,
  Operator,
  Subgraph,
  Tensor,
)

_OP = tflite.BuiltinOperator


def _float(name, data=None):
  return Tensor(shape=(4,), dtype=tflite.TensorType.FLOAT32, name=name,
                data=data)


def _opcodes(buffer: bytes, subgraph_index: int = 0):
  model = model_editor.read(buffer)
  return [op.opcode for op in model.subgraphs[subgraph_index].operators]


class ReorderTest(unittest.TestCase):

  def _dequantize_model(self) -> bytes:
    """DEQUANTIZE(weights), RELU(input), ADD(relu, dequantized)."""
    self.weights_data = np.array([1, 2, 3, 4], dtype=np.int8)
    weights = Tensor(shape=(4,), dtype=tflite.TensorType.INT8,
                     name="weights", data=self.weights_data)
    dequantized = _float("dequantized")
    inp = _float("input")
    relu = _float("relu")
    out = _float("output")
    return bytes(
      Model(subgraphs=[
        Subgraph(
          inputs=[inp],
          outputs=[out],
          operators=[
            Operator(opcode=_OP.DEQUANTIZE, inputs=[weights],
                     outputs=[dequantized]),
            Operator(opcode=_OP.RELU, inputs=[inp], outputs=[relu]),
            Operator(opcode=_OP.ADD, inputs=[relu, dequantized],
                     outputs=[out]),
          ],
        )
      ]).build())

  def test_moves_op_next_to_consumer(self):
    result = reorder_ops.reorder(self._dequantize_model(), ["dequantize"])
    self.assertEqual(_opcodes(result), [_OP.RELU, _OP.DEQUANTIZE, _OP.ADD])

  def test_preserves_dataflow_and_data(self):
    result = model_editor.read(
      reorder_ops.reorder(self._dequantize_model(), ["Dequantize"]))
    sg = result.subgraphs[0]
    relu, dequantize, add = sg.operators
    self.assertIs(add.inputs[0], relu.outputs[0])
    self.assertIs(add.inputs[1], dequantize.outputs[0])
    self.assertIs(sg.outputs[0], add.outputs[0])
    np.testing.assert_array_equal(
      np.frombuffer(dequantize.inputs[0].buffer.data, dtype=np.int8),
      self.weights_data)

  def test_no_ops_leaves_order(self):
    result = reorder_ops.reorder(self._dequantize_model(), [])
    self.assertEqual(_opcodes(result), [_OP.DEQUANTIZE, _OP.RELU, _OP.ADD])

  def test_unknown_op_name(self):
    with self.assertRaises(ValueError):
      reorder_ops.reorder(self._dequantize_model(), ["not_an_op"])

  def test_keeps_op_with_unconsumed_output(self):
    inp = _float("input")
    unused = _float("unused")
    out = _float("output")
    model = bytes(
      Model(subgraphs=[
        Subgraph(
          inputs=[inp],
          outputs=[out],
          operators=[
            Operator(opcode=_OP.DEQUANTIZE, inputs=[inp], outputs=[unused]),
            Operator(opcode=_OP.RELU, inputs=[inp], outputs=[out]),
          ],
        )
      ]).build())
    result = reorder_ops.reorder(model, ["dequantize"])
    self.assertEqual(_opcodes(result), [_OP.RELU, _OP.DEQUANTIZE])

  def test_read_variable_stays_before_assign(self):
    resource = Tensor(shape=(), dtype=tflite.TensorType.RESOURCE,
                      name="handle")
    inp = _float("input")
    read = _float("read")
    relu = _float("relu")
    out = _float("output")
    model = bytes(
      Model(subgraphs=[
        Subgraph(
          inputs=[inp],
          outputs=[out],
          operators=[
            Operator(opcode=_OP.VAR_HANDLE, outputs=[resource],
                     options=tflite.VarHandleOptionsT()),
            Operator(opcode=_OP.READ_VARIABLE, inputs=[resource],
                     outputs=[read]),
            Operator(opcode=_OP.RELU, inputs=[inp], outputs=[relu]),
            Operator(opcode=_OP.ASSIGN_VARIABLE, inputs=[resource, relu]),
            Operator(opcode=_OP.ADD, inputs=[read, relu], outputs=[out]),
          ],
        )
      ]).build())
    result = reorder_ops.reorder(model, ["read_variable"])
    self.assertEqual(_opcodes(result), [
      _OP.VAR_HANDLE,
      _OP.RELU,
      _OP.READ_VARIABLE,
      _OP.ASSIGN_VARIABLE,
      _OP.ADD,
    ])

  def test_read_variable_stays_before_if_that_assigns(self):
    """The IF's then branch assigns the variable through its resource input."""

    def resource(name):
      return Tensor(shape=(), dtype=tflite.TensorType.RESOURCE, name=name)

    handle = resource("handle")
    cond = Tensor(shape=(), dtype=tflite.TensorType.BOOL, name="cond")
    inp = _float("input")
    read = _float("read")
    if_out = _float("if_out")
    out = _float("output")
    main = Subgraph(
      inputs=[cond, inp],
      outputs=[out],
      operators=[
        Operator(opcode=_OP.VAR_HANDLE, outputs=[handle],
                 options=tflite.VarHandleOptionsT()),
        Operator(opcode=_OP.READ_VARIABLE, inputs=[handle], outputs=[read]),
        Operator(opcode=_OP.IF, inputs=[cond, handle, inp], outputs=[if_out],
                 options=tflite.IfOptionsT(thenSubgraphIndex=1,
                                           elseSubgraphIndex=2)),
        Operator(opcode=_OP.ADD, inputs=[read, if_out], outputs=[out]),
      ],
    )
    then_handle = resource("then_handle")
    then_value = _float("then_value")
    then_branch = Subgraph(
      inputs=[then_handle, then_value],
      outputs=[then_value],
      operators=[
        Operator(opcode=_OP.ASSIGN_VARIABLE,
                 inputs=[then_handle, then_value]),
      ],
    )
    else_value = _float("else_value")
    else_branch = Subgraph(inputs=[resource("else_handle"), else_value],
                           outputs=[else_value])
    model = bytes(Model(subgraphs=[main, then_branch, else_branch]).build())

    result = reorder_ops.reorder(model, ["read_variable"])
    self.assertEqual(_opcodes(result),
                     [_OP.VAR_HANDLE, _OP.READ_VARIABLE, _OP.IF, _OP.ADD])
    self.assertEqual(_opcodes(result, 1), [_OP.ASSIGN_VARIABLE])

  def test_main_writes_model(self):
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as tmp:
      input_path = Path(tmp) / "in.tflite"
      output_path = Path(tmp) / "out.tflite"
      input_path.write_bytes(self._dequantize_model())
      reorder_ops.main([
        f"--input={input_path}",
        f"--output={output_path}",
        "--ops=dequantize",
      ])
      self.assertEqual(_opcodes(output_path.read_bytes()),
                       [_OP.RELU, _OP.DEQUANTIZE, _OP.ADD])


if __name__ == "__main__":
  unittest.main()
