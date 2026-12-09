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
  pending operators, so this is done recursively. Pending operators left at
  the end of the subgraph are appended last.

  Naming CUSTOM moves every custom operator, such as DECODE. IF, WHILE,
  CALL_ONCE and ASSIGN_VARIABLE cannot be named: they may assign variables,
  so they are never moved.

  Moving an operator later is only safe if it reads nothing that changes in
  between. The only state an operator can read that another operator
  writes, other than through tensors, is a resource variable. Custom
  operators, such as DECODE, are taken to be benign: they are assumed not
  to assign variables or call subgraphs. So a pending
  READ_VARIABLE is appended before any operator that assigns its variable:
  an ASSIGN_VARIABLE, or a CALL_ONCE, IF or WHILE whose called subgraphs
  assign it. Called subgraphs are processed, once each, when the operator
  calling them is reached, to learn which variables they assign.

  In a valid model a variable is assigned before it is first read: by an
  ASSIGN_VARIABLE earlier in the same subgraph, or in the init subgraph of
  a CALL_ONCE that comes before the read. Operators only ever move later,
  so a READ_VARIABLE never moves ahead of the assignment that initializes
  its variable. Only later assignments, which update the variable, can
  hold a read back.

  A variable is identified by the container and shared name of the
  VAR_HANDLE operators that create its resource tensors, so VAR_HANDLE
  operators in different subgraphs can refer to the same variable.
"""

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from tflite_micro.tensorflow.lite.micro.python import (
  schema_py_generated as tflite,
)
from tflite_micro.tensorflow.lite.micro.tools import model_editor

# A small integer naming one resource variable, assigned in the order
# variables are first seen.
_VarHandleId = int
# A set of variables, such as the variables a subgraph assigns.
_VarHandles = Set[_VarHandleId]
_SubgraphIndex = int

_VarHandleByName = Dict[Tuple[Optional[str], str], _VarHandleId]
"""{ ( container_name | None, resource_name ) : var_handle_id }"""

_VarHandleByTensor = Dict[model_editor.Tensor, _VarHandleId]
"""{ resource_tensor : var_handle_id }"""

_PendingOps = List[Dict[model_editor.Tensor, model_editor.Operator]]
"""[ { output_tensor : operator } ] indexed by subgraph"""


class _Context:
  """The state of one reordering pass over a model.

  The context holds the stack of operators currently being processed,
  the pending operators which may be relocated, the reordered operator
  list of each subgraph, and what is known about resource variables.

  Operators and tensors are keyed by object identity. The model editor
  gives each subgraph its own tensor objects, so a tensor also identifies
  its subgraph.
  """

  def __init__(self,
               model: model_editor.Model,
               ops: List[int],
               debug: bool = False) -> None:
    """Initialize the context.

    Args:
      model: The model to reorder. Its subgraphs are changed in place.
      ops: The BuiltinOperator values of the operators to reorder.
      debug: Whether to print each subgraph as it is reordered.
    """
    self._model = model
    num_subgraphs = len(model.subgraphs)
    # The operator being processed is on top. Processing a pending operator
    # pushes it, so it becomes current while its own inputs are resolved.
    self._current_op_stack: List[model_editor.Operator] = []
    # The new operator list of each subgraph, built up in order.
    self._reordered_operators: List[List[model_editor.Operator]] = [
        [] for _ in range(num_subgraphs)
    ]
    self._subgraph_processed: List[bool] = [False] * num_subgraphs
    # The variables each processed subgraph assigns, including through the
    # subgraphs it calls.
    self._subgraph_modified_vars: List[_VarHandles] = [
        set() for _ in range(num_subgraphs)
    ]
    self._pending_ops: _PendingOps = [{} for _ in range(num_subgraphs)]
    # Operators don't know their subgraph, so record it for each.
    self._subgraph_of_op: Dict[model_editor.Operator, _SubgraphIndex] = {
        op: subgraph_index
        for subgraph_index, subgraph in enumerate(model.subgraphs)
        for op in subgraph.operators
    }
    self._var_handles_by_name: _VarHandleByName = {}
    self._var_handles_by_tensor: _VarHandleByTensor = {}
    self._current_var_handle_id: _VarHandleId = 0
    self._ops_to_reorder: List[int] = ops
    self._debug = debug

  @property
  def model(self) -> model_editor.Model:
    return self._model

  @property
  def debug(self) -> bool:
    return self._debug

  def subgraph_index(self, op: model_editor.Operator) -> _SubgraphIndex:
    """Return the index of the subgraph an operator belongs to."""
    return self._subgraph_of_op[op]

  def current_op(self) -> model_editor.Operator:
    return self._current_op_stack[-1]

  def push_current_op(self, op: model_editor.Operator) -> None:
    self._current_op_stack.append(op)

  def pop_current_op(self) -> None:
    _ = self._current_op_stack.pop()

  def append_to_reordered_operations(self, op: model_editor.Operator) -> None:
    """Place an operator next in its subgraph's new operator list."""
    self._reordered_operators[self.subgraph_index(op)].append(op)

  def reordered_operations(
      self, subgraph_index: _SubgraphIndex) -> List[model_editor.Operator]:
    return self._reordered_operators[subgraph_index]

  def is_subgraph_processed(self, subgraph_index: _SubgraphIndex) -> bool:
    return self._subgraph_processed[subgraph_index]

  def mark_subgraph_processed(self, subgraph_index: _SubgraphIndex) -> None:
    self._subgraph_processed[subgraph_index] = True

  def subgraph_var_handles(self,
                           subgraph_index: _SubgraphIndex) -> _VarHandles:
    """Return the variables a processed subgraph assigns."""
    return self._subgraph_modified_vars[subgraph_index]

  def set_subgraph_var_handles(self, subgraph_index: _SubgraphIndex,
                               handles: _VarHandles) -> None:
    """Record variables a subgraph assigns, adding to those already known."""
    self._subgraph_modified_vars[subgraph_index] |= handles

  def add_pending_op(self, op: model_editor.Operator) -> None:
    """Hold an operator back until something reads any of its outputs.

    The operator is recorded under each of its output tensors, so a read
    of any one of them finds it.
    """
    assert op.outputs
    pending = self._pending_ops[self.subgraph_index(op)]
    for key in op.outputs:
      # A tensor has a single producer, so it can't already be pending.
      assert key not in pending
      pending[key] = op

  def remove_pending_op(self, op: model_editor.Operator) -> None:
    """Stop holding an operator, before it is placed.

    Its entries for all its outputs are removed, so reads of its other
    outputs no longer find it.
    """
    pending = self._pending_ops[self.subgraph_index(op)]
    for key in op.outputs:
      assert pending[key] is op
      del pending[key]

  def get_pending_op(
      self, tensor: Optional[model_editor.Tensor],
      subgraph_index: _SubgraphIndex) -> Optional[model_editor.Operator]:
    """Return the pending operator producing a tensor, or None if none is."""
    if tensor is None:
      # an absent optional operator input
      return None
    return self._pending_ops[subgraph_index].get(tensor)

  def pending_ops(
      self, subgraph_index: _SubgraphIndex) -> List[model_editor.Operator]:
    """Return a subgraph's pending operators, in the order they were held.

    Each operator is returned once, though it is recorded under each of
    its outputs.
    """
    # dict.fromkeys() drops repeats, keeping the first of each in order.
    # It is a copy, so the caller can remove operators while iterating.
    return list(dict.fromkeys(self._pending_ops[subgraph_index].values()))

  def get_pending_read_var_ops_by_handle(
      self, var_handle_id: _VarHandleId,
      subgraph_index: _SubgraphIndex) -> List[model_editor.Operator]:
    """Return a subgraph's pending READ_VARIABLE operators of a variable."""
    result: List[model_editor.Operator] = []
    for op in self.pending_ops(subgraph_index):
      if op.opcode != tflite.BuiltinOperator.READ_VARIABLE:
        continue
      # inputs[0] is the resource tensor of the variable read
      if self.get_var_handle(op.inputs[0]) == var_handle_id:
        result.append(op)
    return result

  def can_be_pending_op(self, op: model_editor.Operator) -> bool:
    """Return whether an operator is to be reordered.

    An operator with no outputs can't be pending, as it is placed when one
    of its outputs is first read.
    """
    return op.opcode in self._ops_to_reorder and len(op.outputs) > 0

  def create_var_handle(
      self, container_name: Optional[str], resource_name: str,
      resource_tensor: model_editor.Tensor) -> _VarHandleId:
    """Record the resource tensor a VAR_HANDLE operator outputs.

    VAR_HANDLE operators with the same container and shared name refer to
    the same variable, so they get the same id.

    Returns:
      The id of the variable.
    """
    key = (container_name, resource_name)
    var_handle_id = self._var_handles_by_name.get(key)
    if var_handle_id is None:
      var_handle_id = self._current_var_handle_id
      self._current_var_handle_id += 1
      self._var_handles_by_name[key] = var_handle_id

    self.add_var_handle(resource_tensor, var_handle_id)

    return var_handle_id

  def get_var_handle(self,
                     resource_tensor: model_editor.Tensor) -> _VarHandleId:
    """Return the id of the variable a resource tensor refers to."""
    return self._var_handles_by_tensor[resource_tensor]

  def add_var_handle(self, resource_tensor: model_editor.Tensor,
                     var_handle_id: _VarHandleId) -> None:
    assert resource_tensor not in self._var_handles_by_tensor
    self._var_handles_by_tensor[resource_tensor] = var_handle_id

  def pass_var_handles(self,
                       caller_inputs: List[Optional[model_editor.Tensor]],
                       subgraph_index: _SubgraphIndex) -> None:
    """Give a called subgraph's inputs the var handles of the caller's inputs.

    A resource tensor passed to an IF or WHILE operator reaches the called
    subgraph as one of its inputs, which refers to the same variable.

    Args:
      caller_inputs: The calling operator's inputs that map, in order, to
        the called subgraph's inputs.
      subgraph_index: The index of the called subgraph.
    """
    callee_inputs = self._model.subgraphs[subgraph_index].inputs
    for caller_tensor, callee_tensor in zip(caller_inputs, callee_inputs):
      if caller_tensor is None:
        continue
      var_handle_id = self._var_handles_by_tensor.get(caller_tensor)
      if var_handle_id is None:
        # not a resource tensor
        continue
      # A subgraph called from more than one place must get the same
      # variable in the same input each time.
      existing = self._var_handles_by_tensor.get(callee_tensor)
      assert existing is None or existing == var_handle_id
      self._var_handles_by_tensor[callee_tensor] = var_handle_id


# Each _process_operator_* function handles the current operator of the
# context, one kind of operator each. Those that can assign variables
# return the ids of the variables they assign, so the caller can keep
# pending READ_VARIABLE operators of those variables ahead of them.


def _process_operator_var_handle(context: _Context) -> None:
  """Handle a VAR_HANDLE operator, recording the variable it refers to."""
  op = context.current_op()
  options = op.options
  assert isinstance(options, tflite.VarHandleOptionsT)
  _ = context.create_var_handle(options.container, options.sharedName,
                                op.outputs[0])
  # A VAR_HANDLE has no inputs, so it can be placed now unless it is being
  # moved next to its first reader.
  if context.can_be_pending_op(op):
    context.add_pending_op(op)
  else:
    context.append_to_reordered_operations(op)


def _process_operator_assign_variable(context: _Context) -> _VarHandles:
  """Handle an ASSIGN_VARIABLE operator.

  Pending reads of the variable are placed first, so they still read the
  value from before the assignment.
  """
  assign_op = context.current_op()
  # inputs[0] is the resource tensor of the variable assigned
  var_handle_id = context.get_var_handle(assign_op.inputs[0])
  for read_var_op in context.get_pending_read_var_ops_by_handle(
      var_handle_id, context.subgraph_index(assign_op)):
    context.remove_pending_op(read_var_op)
    _process_read_var_pending_ops(context, read_var_op)

  _process_pending_ops(context)

  return set([var_handle_id])


def _process_operator_call_once(context: _Context) -> _VarHandles:
  """Handle a CALL_ONCE operator, which runs its init subgraph.

  The init subgraph is reordered first, to learn which variables it
  assigns. Pending reads of those variables are placed before the
  CALL_ONCE.
  """
  op = context.current_op()
  options = op.options
  assert isinstance(options, tflite.CallOnceOptionsT)
  var_handles: _VarHandles = _process_subgraph(context,
                                               options.initSubgraphIndex)
  for var_handle_id in var_handles:
    for read_var_op in context.get_pending_read_var_ops_by_handle(
        var_handle_id, context.subgraph_index(op)):
      context.remove_pending_op(read_var_op)
      _process_read_var_pending_ops(context, read_var_op)

  # CALL_ONCE has no inputs, so no pending operator feeds it.
  context.append_to_reordered_operations(op)

  return var_handles


def _process_operator_if(context: _Context) -> _VarHandles:
  """Handle an IF operator, which runs one of two branch subgraphs.

  Both branches are reordered first, to learn which variables either may
  assign. Pending reads of those variables are placed before the IF.
  """
  op = context.current_op()
  options = op.options
  assert isinstance(options, tflite.IfOptionsT)
  # inputs[0] is the condition; the rest are the branch subgraph inputs
  context.pass_var_handles(op.inputs[1:], options.thenSubgraphIndex)
  context.pass_var_handles(op.inputs[1:], options.elseSubgraphIndex)
  var_handles: _VarHandles = _process_subgraph(context,
                                               options.thenSubgraphIndex)
  var_handles |= _process_subgraph(context, options.elseSubgraphIndex)
  for var_handle_id in var_handles:
    for read_var_op in context.get_pending_read_var_ops_by_handle(
        var_handle_id, context.subgraph_index(op)):
      context.remove_pending_op(read_var_op)
      _process_read_var_pending_ops(context, read_var_op)

  _process_pending_ops(context)

  return var_handles


def _process_operator_while(context: _Context) -> _VarHandles:
  """Handle a WHILE operator, which runs its cond and body subgraphs.

  Both subgraphs are reordered first, to learn which variables either may
  assign. Pending reads of those variables are placed before the WHILE.
  """
  op = context.current_op()
  options = op.options
  assert isinstance(options, tflite.WhileOptionsT)
  # The WHILE inputs are the inputs of both the cond and body subgraphs.
  context.pass_var_handles(op.inputs, options.condSubgraphIndex)
  context.pass_var_handles(op.inputs, options.bodySubgraphIndex)
  var_handles: _VarHandles = _process_subgraph(context,
                                               options.condSubgraphIndex)
  var_handles |= _process_subgraph(context, options.bodySubgraphIndex)
  for var_handle_id in var_handles:
    for read_var_op in context.get_pending_read_var_ops_by_handle(
        var_handle_id, context.subgraph_index(op)):
      context.remove_pending_op(read_var_op)
      _process_read_var_pending_ops(context, read_var_op)

  _process_pending_ops(context)

  return var_handles


def _process_read_var_pending_ops(context: _Context,
                                  read_var_op: model_editor.Operator) -> None:
  """Place a pending READ_VARIABLE operator ahead of the current operator.

  Any pending operators producing its inputs, such as its VAR_HANDLE, are
  placed first.
  """
  subgraph_index = context.subgraph_index(read_var_op)
  for tensor_input in read_var_op.inputs:
    pending_op = context.get_pending_op(tensor_input, subgraph_index)
    if pending_op is not None:
      context.remove_pending_op(pending_op)
      context.push_current_op(pending_op)
      _process_pending_ops(context)
      context.pop_current_op()

  context.append_to_reordered_operations(read_var_op)


def _process_pending_ops(context: _Context) -> None:
  """Place the current operator, after any pending operators it reads.

  Each pending operator producing one of the current operator's inputs is
  placed first, after the pending operators it reads in turn.
  """
  op = context.current_op()
  subgraph_index = context.subgraph_index(op)
  for tensor_input in op.inputs:
    pending_op = context.get_pending_op(tensor_input, subgraph_index)
    if pending_op is not None:
      context.remove_pending_op(pending_op)
      context.push_current_op(pending_op)
      _process_pending_ops(context)
      context.pop_current_op()

  context.append_to_reordered_operations(op)


def _process_subgraph_pending_ops(context: _Context,
                                  subgraph_index: _SubgraphIndex) -> None:
  """Place the operators still pending at the end of a subgraph.

  First those producing the subgraph's outputs, in output order. Then any
  whose output no operator reads, in their original order.
  """
  for tensor in context.model.subgraphs[subgraph_index].outputs:
    pending_op = context.get_pending_op(tensor, subgraph_index)
    if pending_op is not None:
      context.remove_pending_op(pending_op)
      context.push_current_op(pending_op)
      _process_pending_ops(context)
      context.pop_current_op()

  for pending_op in context.pending_ops(subgraph_index):
    context.remove_pending_op(pending_op)
    context.append_to_reordered_operations(pending_op)


def _process_operator(context: _Context) -> _VarHandles:
  """Handle the current operator.

  Returns:
    The ids of the variables the operator assigns, if any.
  """
  op = context.current_op()
  if op.opcode == tflite.BuiltinOperator.VAR_HANDLE:
    _process_operator_var_handle(context)
  elif op.opcode == tflite.BuiltinOperator.ASSIGN_VARIABLE:
    return _process_operator_assign_variable(context)
  elif op.opcode == tflite.BuiltinOperator.IF:
    return _process_operator_if(context)
  elif op.opcode == tflite.BuiltinOperator.WHILE:
    return _process_operator_while(context)
  elif op.opcode == tflite.BuiltinOperator.CALL_ONCE:
    return _process_operator_call_once(context)
  elif context.can_be_pending_op(op):
    context.add_pending_op(op)
  else:
    # Any other operator: place it, after the pending operators it reads.
    # This includes custom operators, such as DECODE, which are taken to
    # be benign: to have no effect beyond writing their outputs.
    _process_pending_ops(context)

  return set()


def _dump_ops(ops: List[model_editor.Operator],
              subgraph_index: _SubgraphIndex) -> None:
  """Print an operator list, for debugging."""
  for index, op in enumerate(ops):
    print(f'op#{index} subgraph#{subgraph_index} {op.opcode_name}')


def _process_subgraph(context: _Context,
                      subgraph_index: _SubgraphIndex) -> _VarHandles:
  """Reorder a subgraph's operators, and those of the subgraphs it calls.

  A subgraph is reordered once; later calls return what was learned the
  first time.

  Returns:
    The ids of the variables the subgraph assigns, including through the
    subgraphs it calls.
  """
  if context.debug:
    print(f'processing subgraph {subgraph_index}')
  if context.is_subgraph_processed(subgraph_index):
    return context.subgraph_var_handles(subgraph_index)

  var_handles: _VarHandles = set()
  subgraph = context.model.subgraphs[subgraph_index]

  # Walk the original operator list; the new one is built in the context.
  for op in subgraph.operators:
    context.push_current_op(op)
    var_handles_processed: _VarHandles = _process_operator(context)
    var_handles.update(var_handles_processed)
    context.pop_current_op()

  _process_subgraph_pending_ops(context, subgraph_index)

  # Every operator must be placed exactly once.
  reordered = context.reordered_operations(subgraph_index)
  assert len(reordered) == len(subgraph.operators)
  subgraph.operators = list(reordered)

  context.mark_subgraph_processed(subgraph_index)
  context.set_subgraph_var_handles(subgraph_index, var_handles)

  if context.debug:
    print(f'finished subgraph {subgraph_index}: {var_handles}')
    _dump_ops(reordered, subgraph_index)
  return var_handles


# Operators that may assign variables. _process_operator() handles them
# itself and never holds them back, so naming one would do nothing.
_NEVER_MOVED = frozenset([
    tflite.BuiltinOperator.ASSIGN_VARIABLE,
    tflite.BuiltinOperator.CALL_ONCE,
    tflite.BuiltinOperator.IF,
    tflite.BuiltinOperator.WHILE,
])


def _op_names_to_values(op_names: List[str]) -> List[int]:
  """Convert operator names to BuiltinOperator values, ignoring case.

  Raises:
    ValueError: If a name is not a builtin operator, or names an operator
      that is never moved.
  """
  op_values = []
  builtin_operators = vars(tflite.BuiltinOperator)
  for name in op_names:
    value = builtin_operators.get(name.upper())
    if value is None:
      raise ValueError(f'unknown operator: {name}')
    if value in _NEVER_MOVED:
      raise ValueError(f'operator cannot be reordered: {name}')
    op_values.append(value)
  return op_values


def reorder_model(model: model_editor.Model,
                  op_names: List[str],
                  debug: bool = False) -> None:
  """Reorder the named operators of a model in place.

  Each operator of a named kind is moved later in its subgraph, to just
  before the first operator that reads any of its outputs. Operators are
  never moved past an operator that changes what they read.

  Args:
    model: The model, as model_editor.read() returns it.
    op_names: Names of the BuiltinOperator kinds to reorder, such as
      'dequantize' (case insensitive). 'custom' names every custom
      operator.
    debug: Whether to print each subgraph as it is reordered.

  Raises:
    ValueError: If a name is not a builtin operator, or is one of IF,
      WHILE, CALL_ONCE and ASSIGN_VARIABLE, which are never moved.
  """
  context = _Context(model, _op_names_to_values(op_names), debug)
  # Subgraph 0 is the main subgraph; the others are reached through the
  # operators that call them.
  _ = _process_subgraph(context, 0)


def reorder(buffer: bytes, op_names: List[str], debug: bool = False) -> bytes:
  """Reorder the named operators in a .tflite flatbuffer.

  See reorder_model() for the arguments and how operators are moved.

  Returns:
    The reordered model, with its buffer data aligned as the schema requires.
  """
  model = model_editor.read(buffer)
  reorder_model(model, op_names, debug)
  # build() aligns the buffer data, so no further alignment pass is needed.
  return bytes(model.build())


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
  """Parse the command line, or argv if given."""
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
      # Split the comma separated list, dropping empty names.
      type=lambda s: [name for name in s.split(',') if name],
      help='comma separated names of operators to reorder (case '
      'insensitive); "custom" names every custom operator')
  parser.add_argument('--debug',
                      action='store_true',
                      help='enable debugging output')
  return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
  """Run the tool, with the command line arguments or argv if given."""
  args = _parse_args(argv)
  output_model = reorder(Path(args.input).read_bytes(), args.ops, args.debug)
  Path(args.output).write_bytes(output_model)
  print('\nreordering and alignment completed.')


if __name__ == '__main__':
  main()
