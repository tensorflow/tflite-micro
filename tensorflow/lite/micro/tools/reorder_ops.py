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
      --ops=<operator_name[,operator_name]...>
"""

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from tflite_micro.tensorflow.lite.micro.python import (
  schema_py_generated as tflite,
)
from tflite_micro.tensorflow.lite.micro.tools import model_editor

VarHandleId = int
VarHandles = Set[VarHandleId]
SubgraphIndex = int

VarHandleByName = Dict[Tuple[Optional[str], str], VarHandleId]
"""VarHandleByName
{ ( container_name | None, resource_name ) : var_handle_id }
"""

VarHandleByTensor = Dict[model_editor.Tensor, VarHandleId]
"""VarHandleByTensor
{ resource_tensor : var_handle_id }
"""

PendingOps = List[Dict[model_editor.Tensor, model_editor.Operator]]
"""PendingOps
[ { output_tensor : operator } ] indexed by subgraph
"""


class Context:
  """
  Context:

  The Context holds the stack of operators currently being processed,
  the list of pending operations which may be relocated,
  and the list of reordered operations representing the new subgraph(s)

  Operators and tensors are keyed by object identity. The model editor
  gives each subgraph its own tensor objects, so a tensor also identifies
  its subgraph.
  """

  def __init__(self,
               model: model_editor.Model,
               ops: List[int],
               debug: bool = False) -> None:
    self._model = model
    num_subgraphs = len(model.subgraphs)
    self._current_op_stack: List[model_editor.Operator] = []
    self._reordered_operators: List[List[model_editor.Operator]] = [
        [] for _ in range(num_subgraphs)
    ]
    self._subgraph_processed: List[bool] = [False] * num_subgraphs
    self._subgraph_modified_vars: List[VarHandles] = [
        set() for _ in range(num_subgraphs)
    ]
    self._pending_ops: PendingOps = [{} for _ in range(num_subgraphs)]
    self._subgraph_of_op: Dict[model_editor.Operator, SubgraphIndex] = {
        op: subgraph_index
        for subgraph_index, subgraph in enumerate(model.subgraphs)
        for op in subgraph.operators
    }
    self._var_handles_by_name: VarHandleByName = {}
    self._var_handles_by_tensor: VarHandleByTensor = {}
    self._current_var_handle_id: VarHandleId = 0
    self._ops_to_reorder: List[int] = ops
    self._debug = debug

  @property
  def model(self) -> model_editor.Model:
    return self._model

  @property
  def debug(self) -> bool:
    return self._debug

  def subgraph_index(self, op: model_editor.Operator) -> SubgraphIndex:
    return self._subgraph_of_op[op]

  def current_op(self) -> model_editor.Operator:
    return self._current_op_stack[-1]

  def push_current_op(self, op: model_editor.Operator) -> None:
    self._current_op_stack.append(op)

  def pop_current_op(self) -> None:
    _ = self._current_op_stack.pop()

  def append_to_reordered_operations(self, op: model_editor.Operator) -> None:
    self._reordered_operators[self.subgraph_index(op)].append(op)

  def reordered_operations(
      self, subgraph_index: SubgraphIndex) -> List[model_editor.Operator]:
    return self._reordered_operators[subgraph_index]

  def is_subgraph_processed(self, subgraph_index: SubgraphIndex) -> bool:
    return self._subgraph_processed[subgraph_index]

  def mark_subgraph_processed(self, subgraph_index: SubgraphIndex) -> None:
    self._subgraph_processed[subgraph_index] = True

  def subgraph_var_handles(self, subgraph_index: SubgraphIndex) -> VarHandles:
    return self._subgraph_modified_vars[subgraph_index]

  def set_subgraph_var_handles(self, subgraph_index: SubgraphIndex,
                               handles: VarHandles) -> None:
    self._subgraph_modified_vars[subgraph_index] |= handles

  def add_pending_op(self, op: model_editor.Operator) -> None:
    assert len(op.outputs) == 1
    key = op.outputs[0]
    pending = self._pending_ops[self.subgraph_index(op)]
    assert key not in pending
    pending[key] = op

  def remove_pending_op(self, op: model_editor.Operator) -> None:
    key = op.outputs[0]
    pending = self._pending_ops[self.subgraph_index(op)]
    assert pending[key] is op
    del pending[key]

  def get_pending_op(
      self, tensor: Optional[model_editor.Tensor],
      subgraph_index: SubgraphIndex) -> Optional[model_editor.Operator]:
    if tensor is None:
      # an absent optional operator input
      return None
    return self._pending_ops[subgraph_index].get(tensor)

  def pending_ops(
      self, subgraph_index: SubgraphIndex) -> List[model_editor.Operator]:
    return list(self._pending_ops[subgraph_index].values())

  def get_pending_read_var_ops_by_handle(
      self, var_handle_id: VarHandleId,
      subgraph_index: SubgraphIndex) -> List[model_editor.Operator]:
    result: List[model_editor.Operator] = []
    for op in self._pending_ops[subgraph_index].values():
      if op.opcode != tflite.BuiltinOperator.READ_VARIABLE:
        continue
      if self.get_var_handle(op.inputs[0]) == var_handle_id:
        result.append(op)
    return result

  def can_be_pending_op(self, op: model_editor.Operator) -> bool:
    return op.opcode in self._ops_to_reorder and len(op.outputs) == 1

  def create_var_handle(
      self, container_name: Optional[str], resource_name: str,
      resource_tensor: model_editor.Tensor) -> VarHandleId:
    key = (container_name, resource_name)
    var_handle_id = self._var_handles_by_name.get(key)
    if var_handle_id is None:
      var_handle_id = self._current_var_handle_id
      self._current_var_handle_id += 1
      self._var_handles_by_name[key] = var_handle_id

    self.add_var_handle(resource_tensor, var_handle_id)

    return var_handle_id

  def get_var_handle(self,
                     resource_tensor: model_editor.Tensor) -> VarHandleId:
    return self._var_handles_by_tensor[resource_tensor]

  def add_var_handle(self, resource_tensor: model_editor.Tensor,
                     var_handle_id: VarHandleId) -> None:
    assert resource_tensor not in self._var_handles_by_tensor
    self._var_handles_by_tensor[resource_tensor] = var_handle_id

  def pass_var_handles(self, caller_inputs: List[Optional[model_editor.Tensor]],
                       subgraph_index: SubgraphIndex) -> None:
    """Give a called subgraph's inputs the var handles of the caller's inputs.

    A resource tensor passed to an IF or WHILE operator reaches the called
    subgraph as one of its inputs, which refers to the same variable.
    """
    callee_inputs = self._model.subgraphs[subgraph_index].inputs
    for caller_tensor, callee_tensor in zip(caller_inputs, callee_inputs):
      if caller_tensor is None:
        continue
      var_handle_id = self._var_handles_by_tensor.get(caller_tensor)
      if var_handle_id is None:
        continue
      existing = self._var_handles_by_tensor.get(callee_tensor)
      assert existing is None or existing == var_handle_id
      self._var_handles_by_tensor[callee_tensor] = var_handle_id


# Begin global methods


def process_operator_var_handle(context: Context) -> None:
  op = context.current_op()
  options = op.options
  assert isinstance(options, tflite.VarHandleOptionsT)
  _ = context.create_var_handle(options.container, options.sharedName,
                                op.outputs[0])
  if context.can_be_pending_op(op):
    context.add_pending_op(op)
  else:
    context.append_to_reordered_operations(op)


def process_operator_assign_variable(context: Context) -> VarHandles:
  assign_op = context.current_op()
  var_handle_id = context.get_var_handle(assign_op.inputs[0])
  for read_var_op in context.get_pending_read_var_ops_by_handle(
      var_handle_id, context.subgraph_index(assign_op)):
    context.remove_pending_op(read_var_op)
    process_read_var_pending_ops(context, read_var_op)

  process_pending_ops(context)

  return set([var_handle_id])


def process_operator_call_once(context: Context) -> VarHandles:
  op = context.current_op()
  options = op.options
  assert isinstance(options, tflite.CallOnceOptionsT)
  var_handles: VarHandles = process_subgraph(context,
                                             options.initSubgraphIndex)
  for var_handle_id in var_handles:
    for read_var_op in context.get_pending_read_var_ops_by_handle(
        var_handle_id, context.subgraph_index(op)):
      context.remove_pending_op(read_var_op)
      process_read_var_pending_ops(context, read_var_op)

  context.append_to_reordered_operations(op)

  return var_handles


def process_operator_if(context: Context) -> VarHandles:
  op = context.current_op()
  options = op.options
  assert isinstance(options, tflite.IfOptionsT)
  # inputs[0] is the condition; the rest are the branch subgraph inputs
  context.pass_var_handles(op.inputs[1:], options.thenSubgraphIndex)
  context.pass_var_handles(op.inputs[1:], options.elseSubgraphIndex)
  var_handles: VarHandles = process_subgraph(context,
                                             options.thenSubgraphIndex)
  var_handles |= process_subgraph(context, options.elseSubgraphIndex)
  for var_handle_id in var_handles:
    for read_var_op in context.get_pending_read_var_ops_by_handle(
        var_handle_id, context.subgraph_index(op)):
      context.remove_pending_op(read_var_op)
      process_read_var_pending_ops(context, read_var_op)

  process_pending_ops(context)

  return var_handles


def process_operator_while(context: Context) -> VarHandles:
  op = context.current_op()
  options = op.options
  assert isinstance(options, tflite.WhileOptionsT)
  context.pass_var_handles(op.inputs, options.condSubgraphIndex)
  context.pass_var_handles(op.inputs, options.bodySubgraphIndex)
  var_handles: VarHandles = process_subgraph(context,
                                             options.condSubgraphIndex)
  var_handles |= process_subgraph(context, options.bodySubgraphIndex)
  for var_handle_id in var_handles:
    for read_var_op in context.get_pending_read_var_ops_by_handle(
        var_handle_id, context.subgraph_index(op)):
      context.remove_pending_op(read_var_op)
      process_read_var_pending_ops(context, read_var_op)

  process_pending_ops(context)

  return var_handles


def process_read_var_pending_ops(context: Context,
                                 read_var_op: model_editor.Operator) -> None:
  """Process READ_VARIABLE operator against any pending operators.
  Then add the READ_VARIABLE operator to the list of reordered operations.
  """
  subgraph_index = context.subgraph_index(read_var_op)
  for tensor_input in read_var_op.inputs:
    pending_op = context.get_pending_op(tensor_input, subgraph_index)
    if pending_op is not None:
      context.remove_pending_op(pending_op)
      context.push_current_op(pending_op)
      process_pending_ops(context)
      context.pop_current_op()

  context.append_to_reordered_operations(read_var_op)


def process_pending_ops(context: Context) -> None:
  """Process current operator against any pending operators.
  Then add the current operator to the list of reordered operations.
  """
  op = context.current_op()
  subgraph_index = context.subgraph_index(op)
  for tensor_input in op.inputs:
    pending_op = context.get_pending_op(tensor_input, subgraph_index)
    if pending_op is not None:
      context.remove_pending_op(pending_op)
      context.push_current_op(pending_op)
      process_pending_ops(context)
      context.pop_current_op()

  context.append_to_reordered_operations(op)


def process_subgraph_pending_ops(context: Context,
                                 subgraph_index: SubgraphIndex) -> None:
  """Process subgraph outputs against any pending operators.
  Then keep any pending operators whose output no operator consumes,
  in their original order.
  """
  for tensor in context.model.subgraphs[subgraph_index].outputs:
    pending_op = context.get_pending_op(tensor, subgraph_index)
    if pending_op is not None:
      context.remove_pending_op(pending_op)
      context.push_current_op(pending_op)
      process_pending_ops(context)
      context.pop_current_op()

  for pending_op in context.pending_ops(subgraph_index):
    context.remove_pending_op(pending_op)
    context.append_to_reordered_operations(pending_op)


def process_operator(context: Context) -> VarHandles:
  op = context.current_op()
  if op.opcode == tflite.BuiltinOperator.VAR_HANDLE:
    process_operator_var_handle(context)
  elif op.opcode == tflite.BuiltinOperator.ASSIGN_VARIABLE:
    return process_operator_assign_variable(context)
  elif op.opcode == tflite.BuiltinOperator.IF:
    return process_operator_if(context)
  elif op.opcode == tflite.BuiltinOperator.WHILE:
    return process_operator_while(context)
  elif op.opcode == tflite.BuiltinOperator.CALL_ONCE:
    return process_operator_call_once(context)
  elif op.opcode == tflite.BuiltinOperator.CUSTOM:
    raise ValueError('Custom operators not supported')
  elif context.can_be_pending_op(op):
    context.add_pending_op(op)
  else:
    process_pending_ops(context)

  return set()


def dump_ops(ops: List[model_editor.Operator],
             subgraph_index: SubgraphIndex) -> None:
  for index, op in enumerate(ops):
    print(f'op#{index} subgraph#{subgraph_index} {op.opcode_name}')


def process_subgraph(context: Context,
                     subgraph_index: SubgraphIndex) -> VarHandles:
  if context.debug:
    print(f'processing subgraph {subgraph_index}')
  if context.is_subgraph_processed(subgraph_index):
    return context.subgraph_var_handles(subgraph_index)

  var_handles: VarHandles = set()
  subgraph = context.model.subgraphs[subgraph_index]

  for op in subgraph.operators:
    context.push_current_op(op)
    var_handles_processed: VarHandles = process_operator(context)
    var_handles.update(var_handles_processed)
    context.pop_current_op()

  process_subgraph_pending_ops(context, subgraph_index)

  reordered = context.reordered_operations(subgraph_index)
  assert len(reordered) == len(subgraph.operators)
  subgraph.operators = list(reordered)

  context.mark_subgraph_processed(subgraph_index)
  context.set_subgraph_var_handles(subgraph_index, var_handles)

  if context.debug:
    print(f'finished subgraph {subgraph_index}: {var_handles}')
    dump_ops(reordered, subgraph_index)
  return var_handles


def op_names_to_values(op_names: List[str]) -> List[int]:
  op_values = []
  builtin_operators = vars(tflite.BuiltinOperator)
  for name in op_names:
    value = builtin_operators.get(name.upper())
    if value is None:
      raise ValueError(f'unknown operator: {name}')
    else:
      op_values.append(value)
  return op_values


def reorder_model(model: model_editor.Model,
                  op_names: List[str],
                  debug: bool = False) -> None:
  """Reorder the named operators in place, starting from subgraph 0."""
  context = Context(model, op_names_to_values(op_names), debug)
  _ = process_subgraph(context, 0)


def reorder(buffer: bytes, op_names: List[str], debug: bool = False) -> bytes:
  """Reorder the named operators in a .tflite flatbuffer.

  Returns:
    The reordered model, with its buffer data aligned as the schema requires.
  """
  model = model_editor.read(buffer)
  reorder_model(model, op_names, debug)
  return bytes(model.build())


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
  parser = argparse.ArgumentParser(
      description='Reorder operators next to the operators that consume '
      'their output tensor.')
  parser.add_argument('--input',
                      required=True,
                      help='path for the .tflite input file')
  parser.add_argument('--output',
                      required=True,
                      help='path for the .tflite output file')
  parser.add_argument(
      '--ops',
      default=[],
      type=lambda s: [name for name in s.split(',') if name],
      help='comma separated names of operators to reorder (case insensitive)')
  parser.add_argument('--debug',
                      action='store_true',
                      help='enable debugging output')
  return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
  args = _parse_args(argv)
  output_model = reorder(Path(args.input).read_bytes(), args.ops, args.debug)
  Path(args.output).write_bytes(output_model)
  print('\nreordering and alignment completed.')


if __name__ == '__main__':
  main()
