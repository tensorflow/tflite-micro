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
  """Reordering of single output operators, and the command line."""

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
    """A named operator moves to just before the operator reading its output.

    DEQUANTIZE is first, but only ADD reads its output, so it moves past
    the unrelated RELU.
    """
    result = reorder_ops.reorder(self._dequantize_model(), ["dequantize"])
    self.assertEqual(_opcodes(result), [_OP.RELU, _OP.DEQUANTIZE, _OP.ADD])

  def test_preserves_dataflow_and_data(self):
    """Reordering changes only the order of operators.

    After the move, each operator still reads the same tensors, the
    subgraph output is unchanged, and the constant weights keep their data.
    The operator name is given in mixed case, which is accepted.
    """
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
    """With no operators named, the original order is kept."""
    result = reorder_ops.reorder(self._dequantize_model(), [])
    self.assertEqual(_opcodes(result), [_OP.DEQUANTIZE, _OP.RELU, _OP.ADD])

  def test_unknown_op_name(self):
    """A name that is not a builtin operator raises ValueError."""
    with self.assertRaises(ValueError):
      reorder_ops.reorder(self._dequantize_model(), ["not_an_op"])

  def test_never_moved_op_names(self):
    """Naming an operator that may assign variables raises ValueError.

    IF, WHILE, CALL_ONCE and ASSIGN_VARIABLE are never moved, so naming
    one is an error rather than silently doing nothing.
    """
    for name in ["if", "while", "call_once", "assign_variable"]:
      with self.subTest(name=name):
        with self.assertRaisesRegex(ValueError, "cannot be reordered"):
          reorder_ops.reorder(self._dequantize_model(), [name])

  def test_keeps_op_with_unconsumed_output(self):
    """A named operator whose output nothing reads is kept, placed last.

    No operator or subgraph output reads the DEQUANTIZE output, so it is
    still pending at the end of the subgraph.
    """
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

  def test_main_writes_model(self):
    """The command line reads a model file and writes the reordered model."""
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


def _resource(name):
  return Tensor(shape=(), dtype=tflite.TensorType.RESOURCE, name=name)


def _var_handle(handle, shared_name="var"):
  """A VAR_HANDLE outputting handle, for the variable named shared_name."""
  return Operator(opcode=_OP.VAR_HANDLE, outputs=[handle],
                  options=tflite.VarHandleOptionsT(sharedName=shared_name))


def _call_once(init_subgraph_index):
  return Operator(
    opcode=_OP.CALL_ONCE,
    options=tflite.CallOnceOptionsT(initSubgraphIndex=init_subgraph_index))


def _init_subgraph(shared_name="var"):
  """A CALL_ONCE init subgraph, assigning a constant to a variable."""
  handle = _resource("init_handle")
  value = _float("init_value", np.zeros(4, dtype=np.float32))
  return Subgraph(operators=[
    _var_handle(handle, shared_name),
    Operator(opcode=_OP.ASSIGN_VARIABLE, inputs=[handle, value]),
  ])


class VariableTest(unittest.TestCase):
  """Reordering of READ_VARIABLE operators.

  In a valid model a variable is assigned before it is first read: by an
  ASSIGN_VARIABLE earlier in the same subgraph, or in the init subgraph of
  a CALL_ONCE earlier in the main subgraph. Every model here follows that
  rule. Operators only move later, so a read can never move ahead of the
  assignment that initializes its variable; these tests check that it also
  never moves past a later assignment of its variable.
  """

  def test_moves_read_variable_after_call_once_init(self):
    """A read of a variable a CALL_ONCE initializes moves to its consumer.

    The init subgraph assigns the variable through its own VAR_HANDLE of
    the same name. The READ_VARIABLE comes after the CALL_ONCE, and nothing
    assigns the variable after it, so it moves past the unrelated RELU. The
    init subgraph is left as it was.
    """
    handle = _resource("handle")
    inp = _float("input")
    read = _float("read")
    relu = _float("relu")
    out = _float("output")
    main = Subgraph(
      inputs=[inp],
      outputs=[out],
      operators=[
        _call_once(1),
        _var_handle(handle),
        Operator(opcode=_OP.READ_VARIABLE, inputs=[handle], outputs=[read]),
        Operator(opcode=_OP.RELU, inputs=[inp], outputs=[relu]),
        Operator(opcode=_OP.ADD, inputs=[read, relu], outputs=[out]),
      ],
    )
    model = bytes(Model(subgraphs=[main, _init_subgraph()]).build())

    result = reorder_ops.reorder(model, ["read_variable"])
    self.assertEqual(_opcodes(result), [
      _OP.CALL_ONCE,
      _OP.VAR_HANDLE,
      _OP.RELU,
      _OP.READ_VARIABLE,
      _OP.ADD,
    ])
    self.assertEqual(_opcodes(result, 1),
                     [_OP.VAR_HANDLE, _OP.ASSIGN_VARIABLE])

  def test_read_variable_stays_before_assign(self):
    """A READ_VARIABLE does not move past a later ASSIGN_VARIABLE.

    The first ASSIGN_VARIABLE initializes the variable, and the read comes
    after it. ADD reads the read's output last, but moving the read next to
    ADD would make it read the value of the second ASSIGN_VARIABLE. So the
    read is placed just before the second assignment, after the unrelated
    RELU.
    """
    handle = _resource("handle")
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
            _var_handle(handle),
            Operator(opcode=_OP.ASSIGN_VARIABLE, inputs=[handle, inp]),
            Operator(opcode=_OP.READ_VARIABLE, inputs=[handle],
                     outputs=[read]),
            Operator(opcode=_OP.RELU, inputs=[inp], outputs=[relu]),
            Operator(opcode=_OP.ASSIGN_VARIABLE, inputs=[handle, relu]),
            Operator(opcode=_OP.ADD, inputs=[read, relu], outputs=[out]),
          ],
        )
      ]).build())

    result = reorder_ops.reorder(model, ["read_variable"])
    self.assertEqual(_opcodes(result), [
      _OP.VAR_HANDLE,
      _OP.ASSIGN_VARIABLE,
      _OP.RELU,
      _OP.READ_VARIABLE,
      _OP.ASSIGN_VARIABLE,
      _OP.ADD,
    ])

  def test_read_variable_stays_before_if_that_assigns(self):
    """A READ_VARIABLE does not move past an IF whose branch assigns it.

    A CALL_ONCE initializes the variable. The IF passes the variable's
    resource tensor to its branches, and the then branch assigns the
    variable through its resource input. So the read in the main subgraph
    stays before the IF, though only ADD, after the IF, reads it.
    """
    handle = _resource("handle")
    cond = Tensor(shape=(), dtype=tflite.TensorType.BOOL, name="cond")
    inp = _float("input")
    read = _float("read")
    if_out = _float("if_out")
    out = _float("output")
    main = Subgraph(
      inputs=[cond, inp],
      outputs=[out],
      operators=[
        _call_once(3),
        _var_handle(handle),
        Operator(opcode=_OP.READ_VARIABLE, inputs=[handle], outputs=[read]),
        Operator(opcode=_OP.IF, inputs=[cond, handle, inp], outputs=[if_out],
                 options=tflite.IfOptionsT(thenSubgraphIndex=1,
                                           elseSubgraphIndex=2)),
        Operator(opcode=_OP.ADD, inputs=[read, if_out], outputs=[out]),
      ],
    )
    then_handle = _resource("then_handle")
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
    else_branch = Subgraph(inputs=[_resource("else_handle"), else_value],
                           outputs=[else_value])
    model = bytes(
      Model(subgraphs=[main, then_branch, else_branch,
                       _init_subgraph()]).build())

    result = reorder_ops.reorder(model, ["read_variable"])
    self.assertEqual(_opcodes(result), [
      _OP.CALL_ONCE,
      _OP.VAR_HANDLE,
      _OP.READ_VARIABLE,
      _OP.IF,
      _OP.ADD,
    ])
    self.assertEqual(_opcodes(result, 1), [_OP.ASSIGN_VARIABLE])

  def test_read_variable_with_while_that_assigns(self):
    """Reads stay before assignments, in a WHILE and in its body.

    A CALL_ONCE initializes the variable, and the WHILE passes its resource
    tensor to the cond and body subgraphs. The body assigns the variable,
    so the read in the main subgraph stays before the WHILE. In the body,
    the read of the value from the previous iteration moves past the
    unrelated RELU, but stays before the body's ASSIGN_VARIABLE.
    """
    handle = _resource("handle")
    inp = _float("input")
    read = _float("read")
    while_handle = _resource("while_handle")
    while_out = _float("while_out")
    out = _float("output")
    main = Subgraph(
      inputs=[inp],
      outputs=[out],
      operators=[
        _call_once(3),
        _var_handle(handle),
        Operator(opcode=_OP.READ_VARIABLE, inputs=[handle], outputs=[read]),
        Operator(opcode=_OP.WHILE, inputs=[handle, inp],
                 outputs=[while_handle, while_out],
                 options=tflite.WhileOptionsT(condSubgraphIndex=1,
                                              bodySubgraphIndex=2)),
        Operator(opcode=_OP.ADD, inputs=[read, while_out], outputs=[out]),
      ],
    )
    cond_value = _float("cond_value")
    limit = _float("limit", np.full(4, 10, dtype=np.float32))
    keep_going = Tensor(shape=(), dtype=tflite.TensorType.BOOL,
                        name="keep_going")
    cond = Subgraph(
      inputs=[_resource("cond_handle"), cond_value],
      outputs=[keep_going],
      operators=[
        Operator(opcode=_OP.LESS, inputs=[cond_value, limit],
                 outputs=[keep_going]),
      ],
    )
    body_handle = _resource("body_handle")
    body_value = _float("body_value")
    previous = _float("previous")
    relu = _float("relu")
    body_out = _float("body_out")
    body = Subgraph(
      inputs=[body_handle, body_value],
      outputs=[body_handle, body_out],
      operators=[
        Operator(opcode=_OP.READ_VARIABLE, inputs=[body_handle],
                 outputs=[previous]),
        Operator(opcode=_OP.RELU, inputs=[body_value], outputs=[relu]),
        Operator(opcode=_OP.ASSIGN_VARIABLE, inputs=[body_handle, relu]),
        Operator(opcode=_OP.ADD, inputs=[previous, relu], outputs=[body_out]),
      ],
    )
    model = bytes(
      Model(subgraphs=[main, cond, body, _init_subgraph()]).build())

    result = reorder_ops.reorder(model, ["read_variable"])
    self.assertEqual(_opcodes(result), [
      _OP.CALL_ONCE,
      _OP.VAR_HANDLE,
      _OP.READ_VARIABLE,
      _OP.WHILE,
      _OP.ADD,
    ])
    self.assertEqual(_opcodes(result, 2), [
      _OP.RELU,
      _OP.READ_VARIABLE,
      _OP.ASSIGN_VARIABLE,
      _OP.ADD,
    ])


def _f32(name, shape):
  return Tensor(shape=shape, dtype=tflite.TensorType.FLOAT32, name=name)


class MultipleOutputTest(unittest.TestCase):
  """Builtin operators with more than one output, such as SPLIT and UNPACK.

  A named operator with several outputs is held back until any one of its
  outputs is read, then placed just before that first reader, once.
  """

  def _split_model(self, first_read: int = 0,
                   with_dequantize: bool = False) -> bytes:
    """SPLIT(input) -> s0, s1, then RELU(input), and two ADDs.

    The first ADD reads split output first_read and the RELU output; the
    second reads the first ADD's output and the other split output. With
    with_dequantize, a DEQUANTIZE comes first, and a third ADD reads its
    output.
    """
    axis = Tensor(shape=(), dtype=tflite.TensorType.INT32, name="axis",
                  data=np.array(0, dtype=np.int32))
    inp = _f32("input", (4,))
    split = [_f32("split0", (2,)), _f32("split1", (2,))]
    relu = _f32("relu", (4,))
    add0 = _f32("add0", (2,))
    add1 = _f32("add1", (2,))
    ops = [
      Operator(opcode=_OP.SPLIT, inputs=[axis, inp], outputs=split,
               options=tflite.SplitOptionsT(numSplits=2)),
      Operator(opcode=_OP.RELU, inputs=[inp], outputs=[relu]),
      Operator(opcode=_OP.ADD, inputs=[split[first_read], relu],
               outputs=[add0]),
      Operator(opcode=_OP.ADD, inputs=[add0, split[1 - first_read]],
               outputs=[add1]),
    ]
    out = add1
    if with_dequantize:
      weights = Tensor(shape=(2,), dtype=tflite.TensorType.INT8,
                       name="weights", data=np.array([1, 2], dtype=np.int8))
      dequantized = _f32("dequantized", (2,))
      out = _f32("output", (2,))
      ops.insert(
        0,
        Operator(opcode=_OP.DEQUANTIZE, inputs=[weights],
                 outputs=[dequantized]))
      ops.append(
        Operator(opcode=_OP.ADD, inputs=[add1, dequantized], outputs=[out]))
    return bytes(
      Model(subgraphs=[Subgraph(inputs=[inp], outputs=[out], operators=ops)
                       ]).build())

  def test_moves_multiple_output_op_to_first_reader(self):
    """A named SPLIT moves to just before the first reader of its outputs.

    The first ADD reads split output 0, so SPLIT moves past the unrelated
    RELU to just before it. The second ADD, which reads split output 1,
    still reads it.
    """
    result = reorder_ops.reorder(self._split_model(), ["split"])
    self.assertEqual(_opcodes(result),
                     [_OP.RELU, _OP.SPLIT, _OP.ADD, _OP.ADD])
    split, add0, add1 = model_editor.read(result).subgraphs[0].operators[1:]
    self.assertIs(add0.inputs[0], split.outputs[0])
    self.assertIs(add1.inputs[1], split.outputs[1])

  def test_first_read_output_need_not_be_first_output(self):
    """A read of any output, not only the first, places the operator.

    The first ADD reads split output 1, and only the second ADD reads
    output 0. SPLIT is placed before the first ADD all the same.
    """
    result = reorder_ops.reorder(self._split_model(first_read=1), ["split"])
    self.assertEqual(_opcodes(result),
                     [_OP.RELU, _OP.SPLIT, _OP.ADD, _OP.ADD])
    split, add0, add1 = model_editor.read(result).subgraphs[0].operators[1:]
    self.assertIs(add0.inputs[0], split.outputs[1])
    self.assertIs(add1.inputs[1], split.outputs[0])

  def test_moves_single_and_multiple_output_ops(self):
    """Named operators with one output and with two both move.

    SPLIT moves to just before the first ADD, and DEQUANTIZE to just before
    the last ADD, which reads its output.
    """
    result = reorder_ops.reorder(self._split_model(with_dequantize=True),
                                 ["split", "dequantize"])
    self.assertEqual(_opcodes(result), [
      _OP.RELU,
      _OP.SPLIT,
      _OP.ADD,
      _OP.ADD,
      _OP.DEQUANTIZE,
      _OP.ADD,
    ])

  def _unpack_only_model(self, outputs_read: str) -> bytes:
    """UNPACK(input) -> u0, u1, then RELU(input), reading some outputs.

    outputs_read says what reads the UNPACK outputs:
      'subgraph': only the subgraph outputs, which are relu, u0, u1.
      'u1': an ADD of u1 and the RELU output; u0 is not read.
      'none': nothing; the RELU output is the subgraph output.
    """
    inp = _f32("input", (2, 4))
    unpack = [_f32("unpack0", (4,)), _f32("unpack1", (4,))]
    relu = _f32("relu", (2, 4))
    ops = [
      Operator(opcode=_OP.UNPACK, inputs=[inp], outputs=unpack,
               options=tflite.UnpackOptionsT(num=2, axis=0)),
      Operator(opcode=_OP.RELU, inputs=[inp], outputs=[relu]),
    ]
    if outputs_read == "subgraph":
      outputs = [relu] + unpack
    elif outputs_read == "u1":
      out = _f32("output", (4,))
      ops.append(
        Operator(opcode=_OP.ADD, inputs=[unpack[1], relu], outputs=[out]))
      outputs = [out]
    else:
      outputs = [relu]
    return bytes(
      Model(subgraphs=[
        Subgraph(inputs=[inp], outputs=outputs, operators=ops)
      ]).build())

  def test_outputs_read_only_as_subgraph_outputs(self):
    """An operator whose outputs only the subgraph outputs read goes last.

    No operator reads the UNPACK outputs, but the subgraph outputs do, so
    UNPACK is placed at the end of the subgraph, once.
    """
    result = reorder_ops.reorder(self._unpack_only_model("subgraph"),
                                 ["unpack"])
    self.assertEqual(_opcodes(result), [_OP.RELU, _OP.UNPACK])

  def test_some_outputs_unread(self):
    """An operator with an unread output is placed before its one reader.

    Nothing reads unpack output 0; ADD reads output 1, so UNPACK moves past
    RELU to just before ADD.
    """
    result = reorder_ops.reorder(self._unpack_only_model("u1"), ["unpack"])
    self.assertEqual(_opcodes(result), [_OP.RELU, _OP.UNPACK, _OP.ADD])

  def test_no_outputs_read_placed_once_at_end(self):
    """An operator none of whose outputs are read is kept, once, last.

    The operator is recorded under both outputs while pending, but must be
    placed only once.
    """
    result = reorder_ops.reorder(self._unpack_only_model("none"), ["unpack"])
    self.assertEqual(_opcodes(result), [_OP.RELU, _OP.UNPACK])

  def test_pending_multiple_output_op_reads_pending_op(self):
    """A pending UNPACK reading a pending DEQUANTIZE is placed after it.

    The first ADD reads unpack output 0, which places UNPACK, which in turn
    places the DEQUANTIZE it reads. Both move past RELU and ABS.
    """
    weights = Tensor(shape=(2, 4), dtype=tflite.TensorType.INT8,
                     name="weights", data=np.arange(8, dtype=np.int8))
    dequantized = _f32("dequantized", (2, 4))
    inp = _f32("input", (4,))
    relu = _f32("relu", (4,))
    absolute = _f32("abs", (4,))
    unpack = [_f32("unpack0", (4,)), _f32("unpack1", (4,))]
    add = _f32("add", (4,))
    out = _f32("output", (4,))
    model = bytes(
      Model(subgraphs=[
        Subgraph(
          inputs=[inp],
          outputs=[out],
          operators=[
            Operator(opcode=_OP.DEQUANTIZE, inputs=[weights],
                     outputs=[dequantized]),
            Operator(opcode=_OP.RELU, inputs=[inp], outputs=[relu]),
            Operator(opcode=_OP.UNPACK, inputs=[dequantized],
                     outputs=unpack,
                     options=tflite.UnpackOptionsT(num=2, axis=0)),
            Operator(opcode=_OP.ABS, inputs=[relu], outputs=[absolute]),
            Operator(opcode=_OP.ADD, inputs=[unpack[0], absolute],
                     outputs=[add]),
            Operator(opcode=_OP.ADD, inputs=[add, unpack[1]], outputs=[out]),
          ],
        )
      ]).build())

    result = reorder_ops.reorder(model, ["dequantize", "unpack"])
    self.assertEqual(_opcodes(result), [
      _OP.RELU,
      _OP.ABS,
      _OP.DEQUANTIZE,
      _OP.UNPACK,
      _OP.ADD,
      _OP.ADD,
    ])

  def _unpack_model(self, unpack_reads_dequantized: bool) -> bytes:
    """DEQUANTIZE, RELU, UNPACK -> u0, u1, ADD(u0, u1), then a final ADD.

    With unpack_reads_dequantized, UNPACK reads the DEQUANTIZE output and
    the final ADD reads RELU. Otherwise UNPACK reads the RELU output and
    the final ADD reads DEQUANTIZE.
    """
    weights = Tensor(shape=(2, 4), dtype=tflite.TensorType.INT8,
                     name="weights", data=np.arange(8, dtype=np.int8))
    dequantized = _f32("dequantized", (2, 4))
    inp = _f32("input", (2, 4))
    relu = _f32("relu", (2, 4))
    u0 = _f32("unpack0", (4,))
    u1 = _f32("unpack1", (4,))
    add = _f32("add", (4,))
    out = _f32("output", (2, 4))
    unpacked, other = ((dequantized, relu) if unpack_reads_dequantized else
                       (relu, dequantized))
    return bytes(
      Model(subgraphs=[
        Subgraph(
          inputs=[inp],
          outputs=[out],
          operators=[
            Operator(opcode=_OP.DEQUANTIZE, inputs=[weights],
                     outputs=[dequantized]),
            Operator(opcode=_OP.RELU, inputs=[inp], outputs=[relu]),
            Operator(opcode=_OP.UNPACK, inputs=[unpacked], outputs=[u0, u1],
                     options=tflite.UnpackOptionsT(num=2, axis=0)),
            Operator(opcode=_OP.ADD, inputs=[u0, u1], outputs=[add]),
            Operator(opcode=_OP.ADD, inputs=[add, other], outputs=[out]),
          ],
        )
      ]).build())

  def test_places_pending_op_before_multiple_output_op(self):
    """A named operator whose output an unnamed UNPACK reads goes before it.

    UNPACK is not named, so it keeps its place. It reads the DEQUANTIZE
    output, so DEQUANTIZE moves past the unrelated RELU to just before
    UNPACK.
    """
    result = reorder_ops.reorder(self._unpack_model(True), ["dequantize"])
    self.assertEqual(_opcodes(result), [
      _OP.RELU,
      _OP.DEQUANTIZE,
      _OP.UNPACK,
      _OP.ADD,
      _OP.ADD,
    ])

  def test_moves_op_past_multiple_output_op(self):
    """A named operator moves past an unnamed UNPACK, left connected.

    Only the final ADD reads the DEQUANTIZE output, so DEQUANTIZE moves
    past RELU, UNPACK and the first ADD. The first ADD still reads both
    UNPACK outputs, in order.
    """
    result = reorder_ops.reorder(self._unpack_model(False), ["dequantize"])
    self.assertEqual(_opcodes(result), [
      _OP.RELU,
      _OP.UNPACK,
      _OP.ADD,
      _OP.DEQUANTIZE,
      _OP.ADD,
    ])
    ops = model_editor.read(result).subgraphs[0].operators
    unpack, add = ops[1], ops[2]
    self.assertEqual([t.name for t in unpack.outputs], ["unpack0", "unpack1"])
    self.assertEqual(add.inputs, unpack.outputs)


_DECODE = "TFLM_DECODE"


def _uint8(name, data=None):
  return Tensor(shape=(4,), dtype=tflite.TensorType.UINT8, name=name,
                data=data)


def _decode(inputs, outputs):
  """A DECODE custom operator, as the compression tools insert."""
  return Operator(opcode=_OP.CUSTOM, custom_code=_DECODE, inputs=inputs,
                  outputs=outputs)


def _ops(buffer: bytes, subgraph_index: int = 0):
  """Return the operators of a subgraph as (opcode, custom_code) pairs."""
  model = model_editor.read(buffer)
  return [(op.opcode, op.custom_code)
          for op in model.subgraphs[subgraph_index].operators]


class DecodeTest(unittest.TestCase):
  """Custom operators, such as DECODE, are handled as benign operators.

  Naming CUSTOM moves every custom operator, like any named operator.
  """

  def test_moves_custom_ops_to_first_consumer(self):
    """Each DECODE moves to just before its original first consumer.

    Both DECODEs start at the top of the subgraph, as can happen after
    compression. Naming CUSTOM moves each to just before the
    FULLY_CONNECTED reading its output, past the operators before that.
    """
    inp = _float("input")
    encoded = [_uint8(f"encoded{i}", np.full(4, i, np.uint8)) for i in (0, 1)]
    ancillary = [_uint8(f"ancillary{i}", np.full(4, 9, np.uint8))
                 for i in (0, 1)]
    weights = [_float(f"weights{i}") for i in (0, 1)]
    fc0 = _float("fc0")
    relu = _float("relu")
    out = _float("output")
    model = bytes(
      Model(subgraphs=[
        Subgraph(
          inputs=[inp],
          outputs=[out],
          operators=[
            _decode([encoded[0], ancillary[0]], [weights[0]]),
            _decode([encoded[1], ancillary[1]], [weights[1]]),
            Operator(opcode=_OP.FULLY_CONNECTED, inputs=[inp, weights[0]],
                     outputs=[fc0]),
            Operator(opcode=_OP.RELU, inputs=[fc0], outputs=[relu]),
            Operator(opcode=_OP.FULLY_CONNECTED, inputs=[relu, weights[1]],
                     outputs=[out]),
          ],
        )
      ]).build())

    result = reorder_ops.reorder(model, ["custom"])
    self.assertEqual(_ops(result), [
      (_OP.CUSTOM, _DECODE),
      (_OP.FULLY_CONNECTED, None),
      (_OP.RELU, None),
      (_OP.CUSTOM, _DECODE),
      (_OP.FULLY_CONNECTED, None),
    ])
    # Each DECODE comes just before the operator that reads its output.
    ops = model_editor.read(result).subgraphs[0].operators
    for decode_index in (0, 3):
      decode, consumer = ops[decode_index], ops[decode_index + 1]
      self.assertIs(consumer.inputs[1], decode.outputs[0])

  def _decode_fc_model(self) -> bytes:
    """DECODE then FULLY_CONNECTED reading it, then RELU, ABS and ADD.

    The DECODE and the FULLY_CONNECTED that consumes its output start next
    to one another. Only the final ADD reads the FULLY_CONNECTED output.
    """
    inp = _float("input")
    encoded = _uint8("encoded", np.arange(4, dtype=np.uint8))
    ancillary = _uint8("ancillary", np.full(4, 9, np.uint8))
    weights = _float("weights")
    fc = _float("fc")
    relu = _float("relu")
    absolute = _float("abs")
    out = _float("output")
    return bytes(
      Model(subgraphs=[
        Subgraph(
          inputs=[inp],
          outputs=[out],
          operators=[
            _decode([encoded, ancillary], [weights]),
            Operator(opcode=_OP.FULLY_CONNECTED, inputs=[inp, weights],
                     outputs=[fc]),
            Operator(opcode=_OP.RELU, inputs=[inp], outputs=[relu]),
            Operator(opcode=_OP.ABS, inputs=[relu], outputs=[absolute]),
            Operator(opcode=_OP.ADD, inputs=[fc, absolute], outputs=[out]),
          ],
        )
      ]).build())

  def test_moves_decode_with_its_moved_consumer(self):
    """A DECODE follows its consumer, when both are named and the consumer moves.

    The FULLY_CONNECTED moves past RELU and ABS to just before the ADD
    reading its output. Placing it places the pending DECODE it reads, so
    the DECODE moves too, and the two end up next to one another again.
    """
    result = reorder_ops.reorder(self._decode_fc_model(),
                                 ["custom", "fully_connected"])
    self.assertEqual(_ops(result), [
      (_OP.RELU, None),
      (_OP.ABS, None),
      (_OP.CUSTOM, _DECODE),
      (_OP.FULLY_CONNECTED, None),
      (_OP.ADD, None),
    ])
    decode, fc, add = model_editor.read(result).subgraphs[0].operators[2:]
    self.assertIs(fc.inputs[1], decode.outputs[0])
    self.assertIs(add.inputs[0], fc.outputs[0])

  def test_unnamed_decode_stays_when_its_consumer_moves(self):
    """A DECODE that is not named stays put, though its consumer moves.

    Only FULLY_CONNECTED is named, so it moves to just before the ADD and
    the DECODE keeps its place at the top. Compare
    test_moves_decode_with_its_moved_consumer.
    """
    result = reorder_ops.reorder(self._decode_fc_model(), ["fully_connected"])
    self.assertEqual(_ops(result), [
      (_OP.CUSTOM, _DECODE),
      (_OP.RELU, None),
      (_OP.ABS, None),
      (_OP.FULLY_CONNECTED, None),
      (_OP.ADD, None),
    ])

  def test_moves_multiple_output_custom_op_to_first_consumer(self):
    """A DECODE with two outputs moves to just before its first consumer.

    The first ADD, after RELU and ABS, reads decode output 0; the second
    ADD reads output 1. Naming CUSTOM moves the DECODE to just before the
    first ADD, its original first consumer, and both ADDs still read it.
    """
    inp = _float("input")
    encoded = [_uint8(f"encoded{i}", np.full(4, i, np.uint8)) for i in (0, 1)]
    ancillary = [_uint8(f"ancillary{i}", np.full(4, 9, np.uint8))
                 for i in (0, 1)]
    decoded = [_float(f"decoded{i}") for i in (0, 1)]
    relu = _float("relu")
    absolute = _float("abs")
    add = _float("add")
    out = _float("output")
    model = bytes(
      Model(subgraphs=[
        Subgraph(
          inputs=[inp],
          outputs=[out],
          operators=[
            _decode([encoded[0], ancillary[0], encoded[1], ancillary[1]],
                    decoded),
            Operator(opcode=_OP.RELU, inputs=[inp], outputs=[relu]),
            Operator(opcode=_OP.ABS, inputs=[relu], outputs=[absolute]),
            Operator(opcode=_OP.ADD, inputs=[decoded[0], absolute],
                     outputs=[add]),
            Operator(opcode=_OP.ADD, inputs=[add, decoded[1]], outputs=[out]),
          ],
        )
      ]).build())

    result = reorder_ops.reorder(model, ["custom"])
    self.assertEqual(_ops(result), [
      (_OP.RELU, None),
      (_OP.ABS, None),
      (_OP.CUSTOM, _DECODE),
      (_OP.ADD, None),
      (_OP.ADD, None),
    ])
    decode, first, second = model_editor.read(result).subgraphs[0].operators[2:]
    self.assertIs(first.inputs[0], decode.outputs[0])
    self.assertIs(second.inputs[1], decode.outputs[1])

  def test_moves_op_past_decode(self):
    """A named operator moves past a DECODE with two outputs.

    The DEQUANTIZE output is first read by the second ADD, so DEQUANTIZE
    moves past the DECODE and the first ADD. The DECODE keeps its custom
    code, its inputs and outputs, and the operators reading its outputs.
    """
    weights = Tensor(shape=(4,), dtype=tflite.TensorType.INT8,
                     name="weights",
                     data=np.array([1, 2, 3, 4], dtype=np.int8))
    dequantized = _float("dequantized")
    encoded = [_uint8(f"encoded{i}", np.full(4, i, np.uint8)) for i in (0, 1)]
    ancillary = [_uint8(f"ancillary{i}", np.full(4, 9, np.uint8))
                 for i in (0, 1)]
    decoded = [_float(f"decoded{i}") for i in (0, 1)]
    inp = _float("input")
    add0 = _float("add0")
    add1 = _float("add1")
    out = _float("output")
    model = bytes(
      Model(subgraphs=[
        Subgraph(
          inputs=[inp],
          outputs=[out],
          operators=[
            Operator(opcode=_OP.DEQUANTIZE, inputs=[weights],
                     outputs=[dequantized]),
            _decode([encoded[0], ancillary[0], encoded[1], ancillary[1]],
                    decoded),
            Operator(opcode=_OP.ADD, inputs=[decoded[0], inp],
                     outputs=[add0]),
            Operator(opcode=_OP.ADD, inputs=[add0, dequantized],
                     outputs=[add1]),
            Operator(opcode=_OP.ADD, inputs=[add1, decoded[1]],
                     outputs=[out]),
          ],
        )
      ]).build())

    result = reorder_ops.reorder(model, ["dequantize"])
    self.assertEqual(_ops(result), [
      (_OP.CUSTOM, _DECODE),
      (_OP.ADD, None),
      (_OP.DEQUANTIZE, None),
      (_OP.ADD, None),
      (_OP.ADD, None),
    ])

    # The DECODE keeps its inputs and outputs.
    sg = model_editor.read(result).subgraphs[0]
    decode = sg.operators[0]
    self.assertEqual([t.name for t in decode.inputs],
                     ["encoded0", "ancillary0", "encoded1", "ancillary1"])
    self.assertEqual([t.name for t in decode.outputs],
                     ["decoded0", "decoded1"])
    self.assertIs(sg.operators[1].inputs[0], decode.outputs[0])
    self.assertIs(sg.operators[4].inputs[1], decode.outputs[1])

  def test_places_pending_op_before_decode_reading_it(self):
    """A named operator whose output a DECODE reads is placed before it.

    The DECODE reads the RESHAPE output, so RESHAPE moves past the
    unrelated RELU to just before the DECODE.
    """
    raw = _uint8("raw", np.arange(4, dtype=np.uint8))
    encoded = _uint8("encoded")
    ancillary = _uint8("ancillary", np.full(4, 9, np.uint8))
    decoded = _float("decoded")
    inp = _float("input")
    relu = _float("relu")
    out = _float("output")
    model = bytes(
      Model(subgraphs=[
        Subgraph(
          inputs=[inp],
          outputs=[out],
          operators=[
            Operator(opcode=_OP.RESHAPE, inputs=[raw], outputs=[encoded]),
            Operator(opcode=_OP.RELU, inputs=[inp], outputs=[relu]),
            _decode([encoded, ancillary], [decoded]),
            Operator(opcode=_OP.ADD, inputs=[decoded, relu], outputs=[out]),
          ],
        )
      ]).build())

    result = reorder_ops.reorder(model, ["reshape"])
    self.assertEqual(_ops(result), [
      (_OP.RELU, None),
      (_OP.RESHAPE, None),
      (_OP.CUSTOM, _DECODE),
      (_OP.ADD, None),
    ])

  def test_moves_read_variable_past_decode(self):
    """A READ_VARIABLE moves past a DECODE.

    A CALL_ONCE initializes the variable before the read. A custom operator
    is assumed not to assign variables, so the DECODE does not hold back
    the pending read the way an ASSIGN_VARIABLE does.
    """
    handle = _resource("handle")
    read = _float("read")
    encoded = _uint8("encoded", np.zeros(4, np.uint8))
    ancillary = _uint8("ancillary", np.full(4, 9, np.uint8))
    decoded = _float("decoded")
    out = _float("output")
    model = bytes(
      Model(subgraphs=[
        Subgraph(
          outputs=[out],
          operators=[
            _call_once(1),
            _var_handle(handle),
            Operator(opcode=_OP.READ_VARIABLE, inputs=[handle],
                     outputs=[read]),
            _decode([encoded, ancillary], [decoded]),
            Operator(opcode=_OP.ADD, inputs=[read, decoded], outputs=[out]),
          ],
        ),
        _init_subgraph(),
      ]).build())

    result = reorder_ops.reorder(model, ["read_variable"])
    self.assertEqual(_ops(result), [
      (_OP.CALL_ONCE, None),
      (_OP.VAR_HANDLE, None),
      (_OP.CUSTOM, _DECODE),
      (_OP.READ_VARIABLE, None),
      (_OP.ADD, None),
    ])


if __name__ == "__main__":
  unittest.main()
