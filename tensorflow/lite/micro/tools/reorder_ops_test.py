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

import contextlib
import io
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
  return Tensor(
    shape=(4,), dtype=tflite.TensorType.FLOAT32, name=name, data=data
  )


def _opcodes(buffer: bytes, subgraph_index: int = 0):
  model = model_editor.read(buffer)
  return [op.opcode for op in model.subgraphs[subgraph_index].operators]


def _labels(buffer: bytes, subgraph_index: int = 0):
  """Label each operator of a subgraph by its kind and first output.

  Operators without outputs are labeled by kind alone. This tells apart
  operators of the same kind, such as two READ_VARIABLEs.
  """
  model = model_editor.read(buffer)
  return [
    f"{op.opcode_name}->{op.outputs[0].name}" if op.outputs else op.opcode_name
    for op in model.subgraphs[subgraph_index].operators
  ]


class ReorderTest(unittest.TestCase):
  """Reordering of single output operators, and the command line."""

  def _dequantize_model(self) -> bytes:
    """DEQUANTIZE(weights), RELU(input), ADD(relu, dequantized)."""
    self.weights_data = np.array([1, 2, 3, 4], dtype=np.int8)
    weights = Tensor(
      shape=(4,),
      dtype=tflite.TensorType.INT8,
      name="weights",
      data=self.weights_data,
    )
    dequantized = _float("dequantized")
    inp = _float("input")
    relu = _float("relu")
    out = _float("output")
    return bytes(
      Model(
        subgraphs=[
          Subgraph(
            inputs=[inp],
            outputs=[out],
            operators=[
              Operator(
                opcode=_OP.DEQUANTIZE, inputs=[weights], outputs=[dequantized]
              ),
              Operator(opcode=_OP.RELU, inputs=[inp], outputs=[relu]),
              Operator(
                opcode=_OP.ADD, inputs=[relu, dequantized], outputs=[out]
              ),
            ],
          )
        ]
      ).build()
    )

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
      reorder_ops.reorder(self._dequantize_model(), ["Dequantize"])
    )
    sg = result.subgraphs[0]
    relu, dequantize, add = sg.operators
    self.assertIs(add.inputs[0], relu.outputs[0])
    self.assertIs(add.inputs[1], dequantize.outputs[0])
    self.assertIs(sg.outputs[0], add.outputs[0])
    weights = dequantize.inputs[0]
    assert weights is not None and weights.buffer is not None
    np.testing.assert_array_equal(
      np.frombuffer(weights.buffer.data, dtype=np.int8), self.weights_data
    )

  def test_no_ops_raises(self):
    """Naming no operators raises ValueError, as there is nothing to do."""
    with self.assertRaisesRegex(ValueError, "no operators"):
      reorder_ops.reorder(self._dequantize_model(), [])

  def test_main_requires_ops(self):
    """The command line rejects a missing --ops, exiting with an error."""
    with contextlib.redirect_stderr(io.StringIO()):
      with self.assertRaises(SystemExit):
        reorder_ops.main(["--input=in.tflite", "--output=out.tflite"])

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
      Model(
        subgraphs=[
          Subgraph(
            inputs=[inp],
            outputs=[out],
            operators=[
              Operator(opcode=_OP.DEQUANTIZE, inputs=[inp], outputs=[unused]),
              Operator(opcode=_OP.RELU, inputs=[inp], outputs=[out]),
            ],
          )
        ]
      ).build()
    )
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
      output = io.StringIO()
      with contextlib.redirect_stdout(output):
        reorder_ops.main(
          [
            f"--input={input_path}",
            f"--output={output_path}",
            "--ops=dequantize",
          ]
        )
      self.assertEqual(
        _opcodes(output_path.read_bytes()), [_OP.RELU, _OP.DEQUANTIZE, _OP.ADD]
      )
      # It reports how many operators moved.
      self.assertIn("subgraph 0: moved 1 of 3 operators", output.getvalue())

  def test_reorder_model_returns_moved_counts(self):
    """reorder_model() returns how many operators moved in each subgraph.

    DEQUANTIZE is placed after RELU, which originally came after it, so one
    operator moved. Naming RELU, which is placed where it was, moves none.
    """
    model = model_editor.read(self._dequantize_model())
    self.assertEqual(reorder_ops.reorder_model(model, ["dequantize"]), {0: 1})
    model = model_editor.read(self._dequantize_model())
    self.assertEqual(reorder_ops.reorder_model(model, ["relu"]), {0: 0})

  def test_offline_memory_plan_rejected(self):
    """A model with an offline memory plan raises ValueError.

    The plan's offsets let tensors share memory based on the original
    operator order, so reordering would make it invalid.
    """
    model = Model(
      metadata={"OfflineMemoryAllocation": bytes(16)},
      subgraphs=[
        Subgraph(
          operators=[
            Operator(
              opcode=_OP.RELU,
              inputs=[_float("input")],
              outputs=[_float("output")],
            ),
          ]
        )
      ],
    )
    with self.assertRaisesRegex(ValueError, "offline memory plan"):
      reorder_ops.reorder(bytes(model.build()), ["relu"])

  def test_long_chain_of_pending_ops(self):
    """A chain of pending operators longer than the recursion limit works.

    3000 named RELUs each read the one before, and only the final ADD reads
    the last, so all are pending when ADD places them. They are placed by
    an explicit stack, not recursion, and move past the unrelated ABS.
    """
    length = 3000
    inp = _float("input")
    absolute = _float("abs")
    out = _float("output")
    ops = []
    previous = inp
    for index in range(length):
      relu = _float(f"relu{index}")
      ops.append(Operator(opcode=_OP.RELU, inputs=[previous], outputs=[relu]))
      previous = relu
    ops.append(Operator(opcode=_OP.ABS, inputs=[inp], outputs=[absolute]))
    ops.append(
      Operator(opcode=_OP.ADD, inputs=[previous, absolute], outputs=[out])
    )
    model = bytes(
      Model(
        subgraphs=[Subgraph(inputs=[inp], outputs=[out], operators=ops)]
      ).build()
    )

    result = reorder_ops.reorder(model, ["relu"])
    self.assertEqual(
      _opcodes(result), [_OP.ABS] + [_OP.RELU] * length + [_OP.ADD]
    )
    self.assertEqual(_labels(result)[1:3], ["RELU->relu0", "RELU->relu1"])

  def test_metadata_buffers_not_duplicated(self):
    """The output keeps one copy of each metadata buffer.

    model_editor.read() keeps the buffers of metadata, and build() writes
    the metadata again into new buffers. The reordered model must have as
    many buffers as the input, and the same metadata.
    """
    model = Model(
      metadata={"min_runtime_version": b"1.5.0"},
      subgraphs=[
        Subgraph(
          operators=[
            Operator(
              opcode=_OP.RELU,
              inputs=[_float("input")],
              outputs=[_float("output")],
            ),
          ]
        )
      ],
    )
    original = bytes(model.build())

    result = reorder_ops.reorder(original, ["relu"])
    self.assertEqual(
      len(model_editor.read(result).buffers),
      len(model_editor.read(original).buffers),
    )
    self.assertEqual(
      model_editor.read(result).metadata, {"min_runtime_version": b"1.5.0"}
    )

  def test_debug_reports_unreached_subgraph(self):
    """With debug, subgraphs that nothing calls are reported, unchanged.

    Subgraph 1 is not called from subgraph 0, so its named DEQUANTIZE is
    not moved, and the debug output lists it as not reached.
    """
    inp = _float("input")
    out = _float("output")
    other_in = _float("other_input")
    other_dequantized = _float("other_dequantized")
    other_relu = _float("other_relu")
    other_out = _float("other_output")
    model = bytes(
      Model(
        subgraphs=[
          Subgraph(
            inputs=[inp],
            outputs=[out],
            operators=[
              Operator(opcode=_OP.RELU, inputs=[inp], outputs=[out]),
            ],
          ),
          Subgraph(
            inputs=[other_in],
            outputs=[other_out],
            operators=[
              Operator(
                opcode=_OP.DEQUANTIZE,
                inputs=[other_in],
                outputs=[other_dequantized],
              ),
              Operator(
                opcode=_OP.RELU, inputs=[other_in], outputs=[other_relu]
              ),
              Operator(
                opcode=_OP.ADD,
                inputs=[other_dequantized, other_relu],
                outputs=[other_out],
              ),
            ],
          ),
        ]
      ).build()
    )

    output = io.StringIO()
    with contextlib.redirect_stdout(output):
      result = reorder_ops.reorder(model, ["dequantize"], debug=True)
    self.assertIn(
      "subgraphs not reached, left as they are: [1]", output.getvalue()
    )
    self.assertEqual(_opcodes(result, 1), [_OP.DEQUANTIZE, _OP.RELU, _OP.ADD])


class InvalidModelTest(unittest.TestCase):
  """Models the tool cannot reorder raise ValueError, not assertions."""

  def test_tensor_with_two_producers(self):
    """Two operators writing one tensor is an invalid model."""
    inp = _float("input")
    out = _float("output")
    model = bytes(
      Model(
        subgraphs=[
          Subgraph(
            inputs=[inp],
            outputs=[out],
            operators=[
              Operator(opcode=_OP.RELU, inputs=[inp], outputs=[out]),
              Operator(opcode=_OP.ABS, inputs=[inp], outputs=[out]),
            ],
          )
        ]
      ).build()
    )
    with self.assertRaisesRegex(ValueError, "more than one producer"):
      reorder_ops.reorder(model, ["relu"])

  def test_missing_options(self):
    """An IF without IfOptions, so without its branches, is invalid."""
    cond = Tensor(shape=(), dtype=tflite.TensorType.BOOL, name="cond")
    out = _float("output")
    model = bytes(
      Model(
        subgraphs=[
          Subgraph(
            inputs=[cond],
            outputs=[out],
            operators=[
              Operator(opcode=_OP.IF, inputs=[cond], outputs=[out]),
            ],
          )
        ]
      ).build()
    )
    with self.assertRaisesRegex(ValueError, "has no IfOptions"):
      reorder_ops.reorder(model, ["relu"])

  def test_error_names_operator_by_position(self):
    """An error names the operator by its position, in a model built in memory.

    Operators of a model built in memory have no index, as read() would
    give them. The IF, second in its subgraph, is named by its position.
    """
    cond = Tensor(shape=(), dtype=tflite.TensorType.BOOL, name="cond")
    model = Model(
      subgraphs=[
        Subgraph(
          inputs=[cond],
          operators=[
            Operator(opcode=_OP.RELU, inputs=[cond], outputs=[_float("relu")]),
            Operator(opcode=_OP.IF, inputs=[cond], outputs=[_float("output")]),
          ],
        )
      ]
    )
    with self.assertRaisesRegex(
      ValueError, "IF operator #1 of subgraph 0 has no IfOptions"
    ):
      reorder_ops.reorder_model(model, ["relu"])

  def test_subgraph_calls_itself(self):
    """A WHILE body that runs a WHILE with itself as body is rejected.

    Processing the body would otherwise never end.
    """

    def while_op(value, result):
      return Operator(
        opcode=_OP.WHILE,
        inputs=[value],
        outputs=[result],
        options=tflite.WhileOptionsT(condSubgraphIndex=2, bodySubgraphIndex=1),
      )

    inp = _float("input")
    out = _float("output")
    body_in = _float("body_input")
    body_out = _float("body_output")
    cond_in = _float("cond_input")
    keep_going = Tensor(
      shape=(), dtype=tflite.TensorType.BOOL, name="keep_going"
    )
    model = bytes(
      Model(
        subgraphs=[
          Subgraph(inputs=[inp], outputs=[out], operators=[while_op(inp, out)]),
          Subgraph(
            inputs=[body_in],
            outputs=[body_out],
            operators=[while_op(body_in, body_out)],
          ),
          Subgraph(
            inputs=[cond_in],
            outputs=[keep_going],
            operators=[
              Operator(
                opcode=_OP.LESS, inputs=[cond_in, cond_in], outputs=[keep_going]
              ),
            ],
          ),
        ]
      ).build()
    )
    with self.assertRaisesRegex(ValueError, "subgraph 1 calls itself"):
      reorder_ops.reorder(model, ["relu"])


def _resource(name):
  return Tensor(shape=(), dtype=tflite.TensorType.RESOURCE, name=name)


def _var_handle(handle, shared_name="var", container=None):
  """A VAR_HANDLE outputting handle, for the variable named shared_name."""
  return Operator(
    opcode=_OP.VAR_HANDLE,
    outputs=[handle],
    options=tflite.VarHandleOptionsT(
      container=container, sharedName=shared_name
    ),
  )


def _call_once(init_subgraph_index):
  return Operator(
    opcode=_OP.CALL_ONCE,
    options=tflite.CallOnceOptionsT(initSubgraphIndex=init_subgraph_index),
  )


def _init_subgraph(*shared_names):
  """A CALL_ONCE init subgraph, assigning a constant to each variable.

  The variables are named shared_names, or "var" if none are given, and
  get ids in that order, as the init subgraph is processed first.
  """
  value = _float("init_value", np.zeros(4, dtype=np.float32))
  operators = []
  for index, name in enumerate(shared_names or ("var",)):
    handle = _resource(f"init_handle{index}")
    operators.append(_var_handle(handle, name))
    operators.append(
      Operator(opcode=_OP.ASSIGN_VARIABLE, inputs=[handle, value])
    )
  return Subgraph(operators=operators)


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
    self.assertEqual(
      _opcodes(result),
      [
        _OP.CALL_ONCE,
        _OP.VAR_HANDLE,
        _OP.RELU,
        _OP.READ_VARIABLE,
        _OP.ADD,
      ],
    )
    self.assertEqual(_opcodes(result, 1), [_OP.VAR_HANDLE, _OP.ASSIGN_VARIABLE])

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
      Model(
        subgraphs=[
          Subgraph(
            inputs=[inp],
            outputs=[out],
            operators=[
              _var_handle(handle),
              Operator(opcode=_OP.ASSIGN_VARIABLE, inputs=[handle, inp]),
              Operator(
                opcode=_OP.READ_VARIABLE, inputs=[handle], outputs=[read]
              ),
              Operator(opcode=_OP.RELU, inputs=[inp], outputs=[relu]),
              Operator(opcode=_OP.ASSIGN_VARIABLE, inputs=[handle, relu]),
              Operator(opcode=_OP.ADD, inputs=[read, relu], outputs=[out]),
            ],
          )
        ]
      ).build()
    )

    result = reorder_ops.reorder(model, ["read_variable"])
    self.assertEqual(
      _opcodes(result),
      [
        _OP.VAR_HANDLE,
        _OP.ASSIGN_VARIABLE,
        _OP.RELU,
        _OP.READ_VARIABLE,
        _OP.ASSIGN_VARIABLE,
        _OP.ADD,
      ],
    )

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
        Operator(
          opcode=_OP.IF,
          inputs=[cond, handle, inp],
          outputs=[if_out],
          options=tflite.IfOptionsT(thenSubgraphIndex=1, elseSubgraphIndex=2),
        ),
        Operator(opcode=_OP.ADD, inputs=[read, if_out], outputs=[out]),
      ],
    )
    then_handle = _resource("then_handle")
    then_value = _float("then_value")
    then_branch = Subgraph(
      inputs=[then_handle, then_value],
      outputs=[then_value],
      operators=[
        Operator(opcode=_OP.ASSIGN_VARIABLE, inputs=[then_handle, then_value]),
      ],
    )
    else_value = _float("else_value")
    else_branch = Subgraph(
      inputs=[_resource("else_handle"), else_value], outputs=[else_value]
    )
    model = bytes(
      Model(
        subgraphs=[main, then_branch, else_branch, _init_subgraph()]
      ).build()
    )

    result = reorder_ops.reorder(model, ["read_variable"])
    self.assertEqual(
      _opcodes(result),
      [
        _OP.CALL_ONCE,
        _OP.VAR_HANDLE,
        _OP.READ_VARIABLE,
        _OP.IF,
        _OP.ADD,
      ],
    )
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
        Operator(
          opcode=_OP.WHILE,
          inputs=[handle, inp],
          outputs=[while_handle, while_out],
          options=tflite.WhileOptionsT(
            condSubgraphIndex=1, bodySubgraphIndex=2
          ),
        ),
        Operator(opcode=_OP.ADD, inputs=[read, while_out], outputs=[out]),
      ],
    )
    cond_value = _float("cond_value")
    limit = _float("limit", np.full(4, 10, dtype=np.float32))
    keep_going = Tensor(
      shape=(), dtype=tflite.TensorType.BOOL, name="keep_going"
    )
    cond = Subgraph(
      inputs=[_resource("cond_handle"), cond_value],
      outputs=[keep_going],
      operators=[
        Operator(
          opcode=_OP.LESS, inputs=[cond_value, limit], outputs=[keep_going]
        ),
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
        Operator(
          opcode=_OP.READ_VARIABLE, inputs=[body_handle], outputs=[previous]
        ),
        Operator(opcode=_OP.RELU, inputs=[body_value], outputs=[relu]),
        Operator(opcode=_OP.ASSIGN_VARIABLE, inputs=[body_handle, relu]),
        Operator(opcode=_OP.ADD, inputs=[previous, relu], outputs=[body_out]),
      ],
    )
    model = bytes(Model(subgraphs=[main, cond, body, _init_subgraph()]).build())

    result = reorder_ops.reorder(model, ["read_variable"])
    self.assertEqual(
      _opcodes(result),
      [
        _OP.CALL_ONCE,
        _OP.VAR_HANDLE,
        _OP.READ_VARIABLE,
        _OP.WHILE,
        _OP.ADD,
      ],
    )
    self.assertEqual(
      _opcodes(result, 2),
      [
        _OP.RELU,
        _OP.READ_VARIABLE,
        _OP.ASSIGN_VARIABLE,
        _OP.ADD,
      ],
    )


class VariableIdentityTest(unittest.TestCase):
  """How resource tensors are matched to variables.

  Each test has two READ_VARIABLEs, both read only by the final ADDs, and
  an ASSIGN_VARIABLE between them and the ADDs. A read of the variable
  assigned must stay before the assignment; a read of another variable
  moves past it. Which reads move shows which variable the assignment's
  resource tensor was matched to.
  """

  def _model(
    self,
    main_ops,
    assign_handle,
    extra_inputs=(),
    extra_subgraphs=(),
    init_names=("v", "w"),
  ):
    """Main subgraph: main_ops, two reads, RELU, ASSIGN, then two ADDs.

    The reads are of resource tensors "hv" and "hw", which main_ops must
    output or extra_inputs include. The ASSIGN_VARIABLE assigns
    assign_handle. Subgraph 1 is a CALL_ONCE init subgraph assigning the
    variables init_names; extra_subgraphs follow it.
    """
    tensors = {}

    def tensor(name):
      if name not in tensors:
        tensors[name] = (
          _resource(name) if name.startswith("h") else _float(name)
        )
      return tensors[name]

    inp = tensor("input")
    ops = [_call_once(1)]
    for opcode, inputs, outputs, options in main_ops:
      ops.append(
        Operator(
          opcode=opcode,
          inputs=[tensor(n) for n in inputs],
          outputs=[tensor(n) for n in outputs],
          options=options,
        )
      )
    ops += [
      Operator(
        opcode=_OP.READ_VARIABLE,
        inputs=[tensor("hv")],
        outputs=[tensor("read_v")],
      ),
      Operator(
        opcode=_OP.READ_VARIABLE,
        inputs=[tensor("hw")],
        outputs=[tensor("read_w")],
      ),
      Operator(opcode=_OP.RELU, inputs=[inp], outputs=[tensor("relu")]),
      Operator(
        opcode=_OP.ASSIGN_VARIABLE,
        inputs=[tensor(assign_handle), tensor("relu")],
      ),
      Operator(
        opcode=_OP.ADD,
        inputs=[tensor("read_v"), tensor("read_w")],
        outputs=[tensor("sum")],
      ),
      Operator(
        opcode=_OP.ADD,
        inputs=[tensor("sum"), tensor("relu")],
        outputs=[tensor("output")],
      ),
    ]
    main = Subgraph(
      inputs=[tensor(n) for n in extra_inputs] + [inp],
      outputs=[tensor("output")],
      operators=ops,
    )
    return bytes(
      Model(
        subgraphs=[main, _init_subgraph(*init_names)] + list(extra_subgraphs)
      ).build()
    )

  def _handles(self):
    """main_ops making "hv" and "hw", the handles of variables v and w."""
    return [
      (_OP.VAR_HANDLE, [], ["hv"], tflite.VarHandleOptionsT(sharedName="v")),
      (_OP.VAR_HANDLE, [], ["hw"], tflite.VarHandleOptionsT(sharedName="w")),
    ]

  # The order when the assignment is of v: read_v stays before it, and
  # read_w moves past it to the first ADD.
  _ASSIGNS_V = [
    "READ_VARIABLE->read_v",
    "ASSIGN_VARIABLE",
    "READ_VARIABLE->read_w",
  ]

  def _tail(self, result):
    """The labels from the first READ_VARIABLE up to the first ADD."""
    labels = _labels(result)
    start = min(
      i for i, label in enumerate(labels) if label.startswith("READ_VARIABLE")
    )
    end = labels.index("ADD->sum")
    return [label for label in labels[start:end] if label != "RELU->relu"]

  def test_missing_and_empty_container_are_one_variable(self):
    """A VAR_HANDLE with no container and one with an empty container match.

    TFLM treats a missing container as an empty one. The assignment is
    through a third handle of v, "ha", with an empty container, while "hv"
    has none; the read of v must still stay before it.
    """
    main_ops = self._handles() + [
      (
        _OP.VAR_HANDLE,
        [],
        ["ha"],
        tflite.VarHandleOptionsT(container="", sharedName="v"),
      ),
    ]
    result = reorder_ops.reorder(self._model(main_ops, "ha"), ["read_variable"])
    self.assertEqual(self._tail(result), self._ASSIGNS_V)

  def test_while_output_refers_to_its_variable(self):
    """A WHILE output resource whose body passes it through is the same variable.

    The WHILE body outputs its resource input unchanged, so the WHILE's
    resource output "hwhile" refers to v. Assigning through it holds back
    the read of v but not the read of w.
    """
    cond_handle = _resource("cond_handle")
    cond_value = _float("cond_value")
    keep_going = Tensor(
      shape=(), dtype=tflite.TensorType.BOOL, name="keep_going"
    )
    cond = Subgraph(
      inputs=[cond_handle, cond_value],
      outputs=[keep_going],
      operators=[
        Operator(
          opcode=_OP.LESS, inputs=[cond_value, cond_value], outputs=[keep_going]
        ),
      ],
    )
    body_handle = _resource("body_handle")
    body_value = _float("body_value")
    body_out = _float("body_out")
    body = Subgraph(
      inputs=[body_handle, body_value],
      outputs=[body_handle, body_out],
      operators=[
        Operator(opcode=_OP.RELU, inputs=[body_value], outputs=[body_out]),
      ],
    )
    main_ops = self._handles() + [
      (
        _OP.WHILE,
        ["hv", "input"],
        ["hwhile", "while_out"],
        tflite.WhileOptionsT(condSubgraphIndex=2, bodySubgraphIndex=3),
      ),
    ]
    result = reorder_ops.reorder(
      self._model(main_ops, "hwhile", extra_subgraphs=[cond, body]),
      ["read_variable"],
    )
    self.assertEqual(self._tail(result), self._ASSIGNS_V)

  def test_if_output_refers_to_variable_both_branches_pass(self):
    """An IF output resource both branches pass through is the same variable.

    Both branches output their resource input unchanged, so the IF's
    resource output "hif" refers to v. Assigning through it holds back the
    read of v but not the read of w.
    """

    def branch(prefix):
      handle = _resource(f"{prefix}_handle")
      return Subgraph(inputs=[handle], outputs=[handle])

    cond_main = ("cond",)
    main_ops = self._handles() + [
      (
        _OP.IF,
        ["cond", "hv"],
        ["hif"],
        tflite.IfOptionsT(thenSubgraphIndex=2, elseSubgraphIndex=3),
      ),
    ]
    model = self._model(
      main_ops,
      "hif",
      extra_inputs=cond_main,
      extra_subgraphs=[branch("then"), branch("else")],
    )
    result = reorder_ops.reorder(model, ["read_variable"])
    self.assertEqual(self._tail(result), self._ASSIGNS_V)

  def test_assignment_to_unknown_variable_holds_back_all_reads(self):
    """An assignment through a resource of unknown origin holds back every read.

    "hx" is a subgraph input, so which variable it refers to is unknown.
    The assignment through it might be of v or w, so both reads stay
    before it, in their original order.
    """
    result = reorder_ops.reorder(
      self._model(self._handles(), "hx", extra_inputs=("hx",)),
      ["read_variable"],
    )
    self.assertEqual(
      self._tail(result),
      [
        "READ_VARIABLE->read_v",
        "READ_VARIABLE->read_w",
        "ASSIGN_VARIABLE",
      ],
    )

  def test_read_of_unknown_variable_held_back_by_any_assignment(self):
    """A read through a resource of unknown origin is held back by any assignment.

    "hw" is a subgraph input here, so the variable read_w reads is unknown,
    and might be v. The assignment of v holds back both reads.
    """
    main_ops = [
      (_OP.VAR_HANDLE, [], ["hv"], tflite.VarHandleOptionsT(sharedName="v")),
    ]
    result = reorder_ops.reorder(
      self._model(main_ops, "hv", extra_inputs=("hw",)), ["read_variable"]
    )
    self.assertEqual(
      self._tail(result),
      [
        "READ_VARIABLE->read_v",
        "READ_VARIABLE->read_w",
        "ASSIGN_VARIABLE",
      ],
    )

  def test_pending_reads_placed_in_original_order(self):
    """Reads held back by one assignment keep their original order.

    The IF's then branch assigns both v and w, so both reads are placed
    before the IF. read_w comes first in the model, though w's variable id
    is the higher, and it stays first.
    """
    then_v = _resource("then_v")
    then_w = _resource("then_w")
    value = _float("then_value", np.ones(4, dtype=np.float32))
    then_branch = Subgraph(
      inputs=[then_v, then_w],
      operators=[
        Operator(opcode=_OP.ASSIGN_VARIABLE, inputs=[then_v, value]),
        Operator(opcode=_OP.ASSIGN_VARIABLE, inputs=[then_w, value]),
      ],
    )
    else_branch = Subgraph(inputs=[_resource("else_v"), _resource("else_w")])
    hv = _resource("hv")
    hw = _resource("hw")
    cond = Tensor(shape=(), dtype=tflite.TensorType.BOOL, name="cond")
    read_v = _float("read_v")
    read_w = _float("read_w")
    out = _float("output")
    main = Subgraph(
      inputs=[cond],
      outputs=[out],
      operators=[
        _call_once(3),
        _var_handle(hv, "v"),
        _var_handle(hw, "w"),
        Operator(opcode=_OP.READ_VARIABLE, inputs=[hw], outputs=[read_w]),
        Operator(opcode=_OP.READ_VARIABLE, inputs=[hv], outputs=[read_v]),
        Operator(
          opcode=_OP.IF,
          inputs=[cond, hv, hw],
          options=tflite.IfOptionsT(thenSubgraphIndex=1, elseSubgraphIndex=2),
        ),
        Operator(opcode=_OP.ADD, inputs=[read_w, read_v], outputs=[out]),
      ],
    )
    model = bytes(
      Model(
        subgraphs=[main, then_branch, else_branch, _init_subgraph("v", "w")]
      ).build()
    )

    result = reorder_ops.reorder(model, ["read_variable"])
    self.assertEqual(
      _labels(result)[3:6],
      [
        "READ_VARIABLE->read_w",
        "READ_VARIABLE->read_v",
        "IF",
      ],
    )

  def _shared_branch_model(self, second_handle: str) -> bytes:
    """Two IFs share a branch that assigns its resource input.

    Main: CALL_ONCE, VAR_HANDLEs "hv" and "hw", READ_VARIABLE of
    "read_handle", RELU, IF(cond, hv), IF(cond, second_handle), then ADD
    of the read and RELU outputs. The read is of "hw" unless second_handle
    is "hw", in which case it is of "hv". "hx", a subgraph input, refers to
    an unknown variable. Both IFs run subgraph 1 for either branch, which
    assigns a constant through its resource input.
    """
    branch_handle = _resource("branch_handle")
    branch = Subgraph(
      inputs=[branch_handle],
      operators=[
        Operator(
          opcode=_OP.ASSIGN_VARIABLE,
          inputs=[branch_handle, _float("value", np.ones(4, dtype=np.float32))],
        ),
      ],
    )
    handles = {name: _resource(name) for name in ("hv", "hw", "hx")}
    cond = Tensor(shape=(), dtype=tflite.TensorType.BOOL, name="cond")
    inp = _float("input")
    read = _float("read")
    relu = _float("relu")
    out = _float("output")
    read_handle = handles["hv" if second_handle == "hw" else "hw"]
    options = tflite.IfOptionsT(thenSubgraphIndex=1, elseSubgraphIndex=1)
    main = Subgraph(
      inputs=[cond, handles["hx"], inp],
      outputs=[out],
      operators=[
        _call_once(2),
        _var_handle(handles["hv"], "v"),
        _var_handle(handles["hw"], "w"),
        Operator(
          opcode=_OP.READ_VARIABLE, inputs=[read_handle], outputs=[read]
        ),
        Operator(opcode=_OP.RELU, inputs=[inp], outputs=[relu]),
        Operator(opcode=_OP.IF, inputs=[cond, handles["hv"]], options=options),
        Operator(
          opcode=_OP.IF, inputs=[cond, handles[second_handle]], options=options
        ),
        Operator(opcode=_OP.ADD, inputs=[read, relu], outputs=[out]),
      ],
    )
    return bytes(
      Model(subgraphs=[main, branch, _init_subgraph("v", "w")]).build()
    )

  def test_subgraph_called_with_different_variables(self):
    """A subgraph given different variables in one input assigns an unknown one.

    The two IFs pass v and w to the shared branch, so its resource input
    refers to an unknown variable, and each IF may assign any variable. The
    read of v moves past RELU, but stays before the first IF.
    """
    result = reorder_ops.reorder(
      self._shared_branch_model("hw"), ["read_variable"]
    )
    self.assertEqual(
      _labels(result)[3:6],
      [
        "RELU->relu",
        "READ_VARIABLE->read",
        "IF",
      ],
    )

  def test_subgraph_called_with_known_then_unknown_variable(self):
    """A subgraph given a known variable, then an unknown one, is cautious.

    The first IF passes v to the shared branch, the second "hx", whose
    variable is unknown and might be w. The branch input is matched before
    any reordering, so it refers to an unknown variable from the start, and
    the read of w stays before the first IF. Matching it to v alone, from
    the first call, would let the read move past both IFs.
    """
    result = reorder_ops.reorder(
      self._shared_branch_model("hx"), ["read_variable"]
    )
    self.assertEqual(
      _labels(result)[3:6],
      [
        "RELU->relu",
        "READ_VARIABLE->read",
        "IF",
      ],
    )

  def test_debug_names_variables(self):
    """With debug, the variables a subgraph writes are listed by name."""
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
      reorder_ops.reorder(
        self._shared_branch_model("hw"), ["read_variable"], debug=True
      )
    self.assertIn("finished subgraph 2: writes ['v', 'w']", output.getvalue())
    self.assertIn(
      "finished subgraph 1: writes ['<unknown>']", output.getvalue()
    )


def _state(name):
  """A variable tensor, holding state an operator updates in place."""
  tensor = _float(name)
  tensor.is_variable = True
  return tensor


class VariableTensorTest(unittest.TestCase):
  """Operators using variable tensors, which hold state such as SVDF's.

  An operator using a variable tensor is taken to both read and write it,
  so operators using the same variable tensor keep their order.
  """

  def test_moves_op_with_its_own_variable_tensor(self):
    """A named operator whose variable tensor nothing else uses moves freely.

    SVDF moves past RELU to the ADD reading its output.
    """
    inp = _float("input")
    svdf = _float("svdf")
    relu = _float("relu")
    out = _float("output")
    model = bytes(
      Model(
        subgraphs=[
          Subgraph(
            inputs=[inp],
            outputs=[out],
            operators=[
              Operator(
                opcode=_OP.SVDF, inputs=[inp, _state("state")], outputs=[svdf]
              ),
              Operator(opcode=_OP.RELU, inputs=[inp], outputs=[relu]),
              Operator(opcode=_OP.ADD, inputs=[svdf, relu], outputs=[out]),
            ],
          )
        ]
      ).build()
    )
    result = reorder_ops.reorder(model, ["svdf"])
    self.assertEqual(_opcodes(result), [_OP.RELU, _OP.SVDF, _OP.ADD])

  def test_op_stays_before_other_user_of_variable_tensor(self):
    """A named operator does not move past another user of its variable tensor.

    ABS reads the state SVDF updates, before ADD reads the SVDF output. So
    SVDF moves past RELU, but stays before ABS.
    """
    state = _state("state")
    inp = _float("input")
    svdf = _float("svdf")
    relu = _float("relu")
    absolute = _float("abs")
    total = _float("sum")
    out = _float("output")
    model = bytes(
      Model(
        subgraphs=[
          Subgraph(
            inputs=[inp],
            outputs=[out],
            operators=[
              Operator(opcode=_OP.SVDF, inputs=[inp, state], outputs=[svdf]),
              Operator(opcode=_OP.RELU, inputs=[inp], outputs=[relu]),
              Operator(opcode=_OP.ABS, inputs=[state], outputs=[absolute]),
              Operator(opcode=_OP.ADD, inputs=[svdf, relu], outputs=[total]),
              Operator(opcode=_OP.ADD, inputs=[total, absolute], outputs=[out]),
            ],
          )
        ]
      ).build()
    )
    result = reorder_ops.reorder(model, ["svdf"])
    self.assertEqual(
      _opcodes(result), [_OP.RELU, _OP.SVDF, _OP.ABS, _OP.ADD, _OP.ADD]
    )

  def test_named_users_of_variable_tensor_keep_order(self):
    """Two named operators using one variable tensor keep their order.

    ADD reads the second SVDF's output first, which would place it ahead
    of the first. Reaching the second SVDF places the first, so they stay
    in order.
    """
    state = _state("state")
    inp = _float("input")
    svdf0 = _float("svdf0")
    relu = _float("relu")
    svdf1 = _float("svdf1")
    out = _float("output")
    model = bytes(
      Model(
        subgraphs=[
          Subgraph(
            inputs=[inp],
            outputs=[out],
            operators=[
              Operator(opcode=_OP.SVDF, inputs=[inp, state], outputs=[svdf0]),
              Operator(opcode=_OP.RELU, inputs=[inp], outputs=[relu]),
              Operator(opcode=_OP.SVDF, inputs=[relu, state], outputs=[svdf1]),
              Operator(opcode=_OP.ADD, inputs=[svdf1, svdf0], outputs=[out]),
            ],
          )
        ]
      ).build()
    )
    result = reorder_ops.reorder(model, ["svdf"])
    self.assertEqual(
      _labels(result),
      [
        "RELU->relu",
        "SVDF->svdf0",
        "SVDF->svdf1",
        "ADD->output",
      ],
    )


def _f32(name, shape):
  return Tensor(shape=shape, dtype=tflite.TensorType.FLOAT32, name=name)


class MultipleOutputTest(unittest.TestCase):
  """Builtin operators with more than one output, such as SPLIT and UNPACK.

  A named operator with several outputs is held back until any one of its
  outputs is read, then placed just before that first reader, once.
  """

  def _split_model(
    self, first_read: int = 0, with_dequantize: bool = False
  ) -> bytes:
    """SPLIT(input) -> s0, s1, then RELU(input), and two ADDs.

    The first ADD reads split output first_read and the RELU output; the
    second reads the first ADD's output and the other split output. With
    with_dequantize, a DEQUANTIZE comes first, and a third ADD reads its
    output.
    """
    axis = Tensor(
      shape=(),
      dtype=tflite.TensorType.INT32,
      name="axis",
      data=np.array(0, dtype=np.int32),
    )
    inp = _f32("input", (4,))
    split = [_f32("split0", (2,)), _f32("split1", (2,))]
    relu = _f32("relu", (4,))
    add0 = _f32("add0", (2,))
    add1 = _f32("add1", (2,))
    ops = [
      Operator(
        opcode=_OP.SPLIT,
        inputs=[axis, inp],
        outputs=split,
        options=tflite.SplitOptionsT(numSplits=2),
      ),
      Operator(opcode=_OP.RELU, inputs=[inp], outputs=[relu]),
      Operator(
        opcode=_OP.ADD, inputs=[split[first_read], relu], outputs=[add0]
      ),
      Operator(
        opcode=_OP.ADD, inputs=[add0, split[1 - first_read]], outputs=[add1]
      ),
    ]
    out = add1
    if with_dequantize:
      weights = Tensor(
        shape=(2,),
        dtype=tflite.TensorType.INT8,
        name="weights",
        data=np.array([1, 2], dtype=np.int8),
      )
      dequantized = _f32("dequantized", (2,))
      out = _f32("output", (2,))
      ops.insert(
        0,
        Operator(
          opcode=_OP.DEQUANTIZE, inputs=[weights], outputs=[dequantized]
        ),
      )
      ops.append(
        Operator(opcode=_OP.ADD, inputs=[add1, dequantized], outputs=[out])
      )
    return bytes(
      Model(
        subgraphs=[Subgraph(inputs=[inp], outputs=[out], operators=ops)]
      ).build()
    )

  def test_moves_multiple_output_op_to_first_reader(self):
    """A named SPLIT moves to just before the first reader of its outputs.

    The first ADD reads split output 0, so SPLIT moves past the unrelated
    RELU to just before it. The second ADD, which reads split output 1,
    still reads it.
    """
    result = reorder_ops.reorder(self._split_model(), ["split"])
    self.assertEqual(_opcodes(result), [_OP.RELU, _OP.SPLIT, _OP.ADD, _OP.ADD])
    split, add0, add1 = model_editor.read(result).subgraphs[0].operators[1:]
    self.assertIs(add0.inputs[0], split.outputs[0])
    self.assertIs(add1.inputs[1], split.outputs[1])

  def test_first_read_output_need_not_be_first_output(self):
    """A read of any output, not only the first, places the operator.

    The first ADD reads split output 1, and only the second ADD reads
    output 0. SPLIT is placed before the first ADD all the same.
    """
    result = reorder_ops.reorder(self._split_model(first_read=1), ["split"])
    self.assertEqual(_opcodes(result), [_OP.RELU, _OP.SPLIT, _OP.ADD, _OP.ADD])
    split, add0, add1 = model_editor.read(result).subgraphs[0].operators[1:]
    self.assertIs(add0.inputs[0], split.outputs[1])
    self.assertIs(add1.inputs[1], split.outputs[0])

  def test_moves_single_and_multiple_output_ops(self):
    """Named operators with one output and with two both move.

    SPLIT moves to just before the first ADD, and DEQUANTIZE to just before
    the last ADD, which reads its output.
    """
    result = reorder_ops.reorder(
      self._split_model(with_dequantize=True), ["split", "dequantize"]
    )
    self.assertEqual(
      _opcodes(result),
      [
        _OP.RELU,
        _OP.SPLIT,
        _OP.ADD,
        _OP.ADD,
        _OP.DEQUANTIZE,
        _OP.ADD,
      ],
    )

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
      Operator(
        opcode=_OP.UNPACK,
        inputs=[inp],
        outputs=unpack,
        options=tflite.UnpackOptionsT(num=2, axis=0),
      ),
      Operator(opcode=_OP.RELU, inputs=[inp], outputs=[relu]),
    ]
    if outputs_read == "subgraph":
      outputs = [relu] + unpack
    elif outputs_read == "u1":
      out = _f32("output", (4,))
      ops.append(
        Operator(opcode=_OP.ADD, inputs=[unpack[1], relu], outputs=[out])
      )
      outputs = [out]
    else:
      outputs = [relu]
    return bytes(
      Model(
        subgraphs=[Subgraph(inputs=[inp], outputs=outputs, operators=ops)]
      ).build()
    )

  def test_outputs_read_only_as_subgraph_outputs(self):
    """An operator whose outputs only the subgraph outputs read goes last.

    No operator reads the UNPACK outputs, but the subgraph outputs do, so
    UNPACK is placed at the end of the subgraph, once.
    """
    result = reorder_ops.reorder(
      self._unpack_only_model("subgraph"), ["unpack"]
    )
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
    weights = Tensor(
      shape=(2, 4),
      dtype=tflite.TensorType.INT8,
      name="weights",
      data=np.arange(8, dtype=np.int8),
    )
    dequantized = _f32("dequantized", (2, 4))
    inp = _f32("input", (4,))
    relu = _f32("relu", (4,))
    absolute = _f32("abs", (4,))
    unpack = [_f32("unpack0", (4,)), _f32("unpack1", (4,))]
    add = _f32("add", (4,))
    out = _f32("output", (4,))
    model = bytes(
      Model(
        subgraphs=[
          Subgraph(
            inputs=[inp],
            outputs=[out],
            operators=[
              Operator(
                opcode=_OP.DEQUANTIZE, inputs=[weights], outputs=[dequantized]
              ),
              Operator(opcode=_OP.RELU, inputs=[inp], outputs=[relu]),
              Operator(
                opcode=_OP.UNPACK,
                inputs=[dequantized],
                outputs=unpack,
                options=tflite.UnpackOptionsT(num=2, axis=0),
              ),
              Operator(opcode=_OP.ABS, inputs=[relu], outputs=[absolute]),
              Operator(
                opcode=_OP.ADD, inputs=[unpack[0], absolute], outputs=[add]
              ),
              Operator(opcode=_OP.ADD, inputs=[add, unpack[1]], outputs=[out]),
            ],
          )
        ]
      ).build()
    )

    result = reorder_ops.reorder(model, ["dequantize", "unpack"])
    self.assertEqual(
      _opcodes(result),
      [
        _OP.RELU,
        _OP.ABS,
        _OP.DEQUANTIZE,
        _OP.UNPACK,
        _OP.ADD,
        _OP.ADD,
      ],
    )

  def _unpack_model(self, unpack_reads_dequantized: bool) -> bytes:
    """DEQUANTIZE, RELU, UNPACK -> u0, u1, ADD(u0, u1), then a final ADD.

    With unpack_reads_dequantized, UNPACK reads the DEQUANTIZE output and
    the final ADD reads RELU. Otherwise UNPACK reads the RELU output and
    the final ADD reads DEQUANTIZE.
    """
    weights = Tensor(
      shape=(2, 4),
      dtype=tflite.TensorType.INT8,
      name="weights",
      data=np.arange(8, dtype=np.int8),
    )
    dequantized = _f32("dequantized", (2, 4))
    inp = _f32("input", (2, 4))
    relu = _f32("relu", (2, 4))
    u0 = _f32("unpack0", (4,))
    u1 = _f32("unpack1", (4,))
    add = _f32("add", (4,))
    out = _f32("output", (2, 4))
    unpacked, other = (
      (dequantized, relu) if unpack_reads_dequantized else (relu, dequantized)
    )
    return bytes(
      Model(
        subgraphs=[
          Subgraph(
            inputs=[inp],
            outputs=[out],
            operators=[
              Operator(
                opcode=_OP.DEQUANTIZE, inputs=[weights], outputs=[dequantized]
              ),
              Operator(opcode=_OP.RELU, inputs=[inp], outputs=[relu]),
              Operator(
                opcode=_OP.UNPACK,
                inputs=[unpacked],
                outputs=[u0, u1],
                options=tflite.UnpackOptionsT(num=2, axis=0),
              ),
              Operator(opcode=_OP.ADD, inputs=[u0, u1], outputs=[add]),
              Operator(opcode=_OP.ADD, inputs=[add, other], outputs=[out]),
            ],
          )
        ]
      ).build()
    )

  def test_places_pending_op_before_multiple_output_op(self):
    """A named operator whose output an unnamed UNPACK reads goes before it.

    UNPACK is not named, so it keeps its place. It reads the DEQUANTIZE
    output, so DEQUANTIZE moves past the unrelated RELU to just before
    UNPACK.
    """
    result = reorder_ops.reorder(self._unpack_model(True), ["dequantize"])
    self.assertEqual(
      _opcodes(result),
      [
        _OP.RELU,
        _OP.DEQUANTIZE,
        _OP.UNPACK,
        _OP.ADD,
        _OP.ADD,
      ],
    )

  def test_moves_op_past_multiple_output_op(self):
    """A named operator moves past an unnamed UNPACK, left connected.

    Only the final ADD reads the DEQUANTIZE output, so DEQUANTIZE moves
    past RELU, UNPACK and the first ADD. The first ADD still reads both
    UNPACK outputs, in order.
    """
    result = reorder_ops.reorder(self._unpack_model(False), ["dequantize"])
    self.assertEqual(
      _opcodes(result),
      [
        _OP.RELU,
        _OP.UNPACK,
        _OP.ADD,
        _OP.DEQUANTIZE,
        _OP.ADD,
      ],
    )
    ops = model_editor.read(result).subgraphs[0].operators
    unpack, add = ops[1], ops[2]
    self.assertEqual([t.name for t in unpack.outputs], ["unpack0", "unpack1"])
    self.assertEqual(add.inputs, unpack.outputs)


_DECODE = "TFLM_DECODE"


def _uint8(name, data=None):
  return Tensor(shape=(4,), dtype=tflite.TensorType.UINT8, name=name, data=data)


def _decode(inputs, outputs):
  """A DECODE custom operator, as the compression tools insert."""
  return Operator(
    opcode=_OP.CUSTOM, custom_code=_DECODE, inputs=inputs, outputs=outputs
  )


def _ops(buffer: bytes, subgraph_index: int = 0):
  """Return the operators of a subgraph as (opcode, custom_code) pairs."""
  model = model_editor.read(buffer)
  return [
    (op.opcode, op.custom_code)
    for op in model.subgraphs[subgraph_index].operators
  ]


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
    ancillary = [
      _uint8(f"ancillary{i}", np.full(4, 9, np.uint8)) for i in (0, 1)
    ]
    weights = [_float(f"weights{i}") for i in (0, 1)]
    fc0 = _float("fc0")
    relu = _float("relu")
    out = _float("output")
    model = bytes(
      Model(
        subgraphs=[
          Subgraph(
            inputs=[inp],
            outputs=[out],
            operators=[
              _decode([encoded[0], ancillary[0]], [weights[0]]),
              _decode([encoded[1], ancillary[1]], [weights[1]]),
              Operator(
                opcode=_OP.FULLY_CONNECTED,
                inputs=[inp, weights[0]],
                outputs=[fc0],
              ),
              Operator(opcode=_OP.RELU, inputs=[fc0], outputs=[relu]),
              Operator(
                opcode=_OP.FULLY_CONNECTED,
                inputs=[relu, weights[1]],
                outputs=[out],
              ),
            ],
          )
        ]
      ).build()
    )

    result = reorder_ops.reorder(model, ["custom"])
    self.assertEqual(
      _ops(result),
      [
        (_OP.CUSTOM, _DECODE),
        (_OP.FULLY_CONNECTED, None),
        (_OP.RELU, None),
        (_OP.CUSTOM, _DECODE),
        (_OP.FULLY_CONNECTED, None),
      ],
    )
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
      Model(
        subgraphs=[
          Subgraph(
            inputs=[inp],
            outputs=[out],
            operators=[
              _decode([encoded, ancillary], [weights]),
              Operator(
                opcode=_OP.FULLY_CONNECTED, inputs=[inp, weights], outputs=[fc]
              ),
              Operator(opcode=_OP.RELU, inputs=[inp], outputs=[relu]),
              Operator(opcode=_OP.ABS, inputs=[relu], outputs=[absolute]),
              Operator(opcode=_OP.ADD, inputs=[fc, absolute], outputs=[out]),
            ],
          )
        ]
      ).build()
    )

  def test_moves_decode_with_its_moved_consumer(self):
    """A DECODE follows its consumer, when both are named and the consumer moves.

    The FULLY_CONNECTED moves past RELU and ABS to just before the ADD
    reading its output. Placing it places the pending DECODE it reads, so
    the DECODE moves too, and the two end up next to one another again.
    """
    result = reorder_ops.reorder(
      self._decode_fc_model(), ["custom", "fully_connected"]
    )
    self.assertEqual(
      _ops(result),
      [
        (_OP.RELU, None),
        (_OP.ABS, None),
        (_OP.CUSTOM, _DECODE),
        (_OP.FULLY_CONNECTED, None),
        (_OP.ADD, None),
      ],
    )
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
    self.assertEqual(
      _ops(result),
      [
        (_OP.CUSTOM, _DECODE),
        (_OP.RELU, None),
        (_OP.ABS, None),
        (_OP.FULLY_CONNECTED, None),
        (_OP.ADD, None),
      ],
    )

  def test_moves_multiple_output_custom_op_to_first_consumer(self):
    """A DECODE with two outputs moves to just before its first consumer.

    The first ADD, after RELU and ABS, reads decode output 0; the second
    ADD reads output 1. Naming CUSTOM moves the DECODE to just before the
    first ADD, its original first consumer, and both ADDs still read it.
    """
    inp = _float("input")
    encoded = [_uint8(f"encoded{i}", np.full(4, i, np.uint8)) for i in (0, 1)]
    ancillary = [
      _uint8(f"ancillary{i}", np.full(4, 9, np.uint8)) for i in (0, 1)
    ]
    decoded = [_float(f"decoded{i}") for i in (0, 1)]
    relu = _float("relu")
    absolute = _float("abs")
    add = _float("add")
    out = _float("output")
    model = bytes(
      Model(
        subgraphs=[
          Subgraph(
            inputs=[inp],
            outputs=[out],
            operators=[
              _decode(
                [encoded[0], ancillary[0], encoded[1], ancillary[1]], decoded
              ),
              Operator(opcode=_OP.RELU, inputs=[inp], outputs=[relu]),
              Operator(opcode=_OP.ABS, inputs=[relu], outputs=[absolute]),
              Operator(
                opcode=_OP.ADD, inputs=[decoded[0], absolute], outputs=[add]
              ),
              Operator(opcode=_OP.ADD, inputs=[add, decoded[1]], outputs=[out]),
            ],
          )
        ]
      ).build()
    )

    result = reorder_ops.reorder(model, ["custom"])
    self.assertEqual(
      _ops(result),
      [
        (_OP.RELU, None),
        (_OP.ABS, None),
        (_OP.CUSTOM, _DECODE),
        (_OP.ADD, None),
        (_OP.ADD, None),
      ],
    )
    decode, first, second = model_editor.read(result).subgraphs[0].operators[2:]
    self.assertIs(first.inputs[0], decode.outputs[0])
    self.assertIs(second.inputs[1], decode.outputs[1])

  def test_moves_op_past_decode(self):
    """A named operator moves past a DECODE with two outputs.

    The DEQUANTIZE output is first read by the second ADD, so DEQUANTIZE
    moves past the DECODE and the first ADD. The DECODE keeps its custom
    code, its inputs and outputs, and the operators reading its outputs.
    """
    weights = Tensor(
      shape=(4,),
      dtype=tflite.TensorType.INT8,
      name="weights",
      data=np.array([1, 2, 3, 4], dtype=np.int8),
    )
    dequantized = _float("dequantized")
    encoded = [_uint8(f"encoded{i}", np.full(4, i, np.uint8)) for i in (0, 1)]
    ancillary = [
      _uint8(f"ancillary{i}", np.full(4, 9, np.uint8)) for i in (0, 1)
    ]
    decoded = [_float(f"decoded{i}") for i in (0, 1)]
    inp = _float("input")
    add0 = _float("add0")
    add1 = _float("add1")
    out = _float("output")
    model = bytes(
      Model(
        subgraphs=[
          Subgraph(
            inputs=[inp],
            outputs=[out],
            operators=[
              Operator(
                opcode=_OP.DEQUANTIZE, inputs=[weights], outputs=[dequantized]
              ),
              _decode(
                [encoded[0], ancillary[0], encoded[1], ancillary[1]], decoded
              ),
              Operator(
                opcode=_OP.ADD, inputs=[decoded[0], inp], outputs=[add0]
              ),
              Operator(
                opcode=_OP.ADD, inputs=[add0, dequantized], outputs=[add1]
              ),
              Operator(
                opcode=_OP.ADD, inputs=[add1, decoded[1]], outputs=[out]
              ),
            ],
          )
        ]
      ).build()
    )

    result = reorder_ops.reorder(model, ["dequantize"])
    self.assertEqual(
      _ops(result),
      [
        (_OP.CUSTOM, _DECODE),
        (_OP.ADD, None),
        (_OP.DEQUANTIZE, None),
        (_OP.ADD, None),
        (_OP.ADD, None),
      ],
    )

    # The DECODE keeps its inputs and outputs.
    sg = model_editor.read(result).subgraphs[0]
    decode = sg.operators[0]
    self.assertEqual(
      [t.name if t else None for t in decode.inputs],
      ["encoded0", "ancillary0", "encoded1", "ancillary1"],
    )
    self.assertEqual([t.name for t in decode.outputs], ["decoded0", "decoded1"])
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
      Model(
        subgraphs=[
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
        ]
      ).build()
    )

    result = reorder_ops.reorder(model, ["reshape"])
    self.assertEqual(
      _ops(result),
      [
        (_OP.RELU, None),
        (_OP.RESHAPE, None),
        (_OP.CUSTOM, _DECODE),
        (_OP.ADD, None),
      ],
    )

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
      Model(
        subgraphs=[
          Subgraph(
            outputs=[out],
            operators=[
              _call_once(1),
              _var_handle(handle),
              Operator(
                opcode=_OP.READ_VARIABLE, inputs=[handle], outputs=[read]
              ),
              _decode([encoded, ancillary], [decoded]),
              Operator(opcode=_OP.ADD, inputs=[read, decoded], outputs=[out]),
            ],
          ),
          _init_subgraph(),
        ]
      ).build()
    )

    result = reorder_ops.reorder(model, ["read_variable"])
    self.assertEqual(
      _ops(result),
      [
        (_OP.CALL_ONCE, None),
        (_OP.VAR_HANDLE, None),
        (_OP.CUSTOM, _DECODE),
        (_OP.READ_VARIABLE, None),
        (_OP.ADD, None),
      ],
    )


if __name__ == "__main__":
  unittest.main()
