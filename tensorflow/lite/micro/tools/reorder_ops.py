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
  pending operators, and those are appended first in turn. Pending
  operators left at the end of the subgraph are appended last.

  Naming CUSTOM moves every custom operator, such as DECODE. IF, WHILE,
  CALL_ONCE and ASSIGN_VARIABLE cannot be named: they may assign variables,
  so they are never moved.

  Moving an operator later is only safe if it reads nothing that changes in
  between. The only state an operator can read that another operator
  writes, other than through tensors, is a resource variable. Custom
  operators, such as DECODE, are taken to be benign: they are assumed not
  to assign variables or call subgraphs. So a pending READ_VARIABLE is
  appended before any operator that assigns its variable: an
  ASSIGN_VARIABLE, or a CALL_ONCE, IF or WHILE whose called subgraphs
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
  operators in different subgraphs can refer to the same variable. As in
  the TFLM runtime, a missing name is the same as an empty one. A resource
  tensor passed to an IF or WHILE refers to the same variable in the called
  subgraphs, and an IF or WHILE output refers to a variable when the called
  subgraphs pass it through. A resource tensor of any other origin refers
  to an unknown variable, which is handled cautiously: a read of an unknown
  variable is held back by any assignment, and an assignment to an unknown
  variable holds back every read.

  Only subgraph 0 and the subgraphs its operators call, directly or not,
  are reordered.

Memory:
  Moving an operator later keeps its input tensors alive longer. When those
  inputs are constants, as for DEQUANTIZE and DECODE, this costs nothing,
  and the moved operator's outputs are alive for less time. When an input
  is an activation, as for RELU or ADD, moving the operator can raise the
  peak memory TFLM plans for its tensor arena.
"""

import argparse
from pathlib import Path
from typing import Dict, FrozenSet, Iterator, List, Optional, Set, Tuple

from tflite_micro.tensorflow.lite.micro.python import (
  schema_py_generated as tflite,
)
from tflite_micro.tensorflow.lite.micro.tools import model_editor

_Op = tflite.BuiltinOperator

# A small integer naming one resource variable, assigned in the order
# variables are first seen.
_VarId = int
# A set of variables, such as the variables a subgraph assigns.
_VarIds = Set[_VarId]
_SubgraphIndex = int

# Stands, in a set of assigned variables, for a variable that is not known:
# every read may read it.
_ANY_VAR: _VarId = -1

# Operators that may assign variables. _process_operator() handles them
# itself and never holds them back, so naming one would do nothing.
_NEVER_MOVED = frozenset([
    _Op.ASSIGN_VARIABLE,
    _Op.CALL_ONCE,
    _Op.IF,
    _Op.WHILE,
])


def _describe(op: model_editor.Operator) -> str:
  """Name an operator in an error message."""
  return f'{op.opcode_name} operator #{op.index}'


def _variable_name(value) -> bytes:
  """Normalize a VAR_HANDLE container or shared name.

  A name read from a model is bytes, one set in Python may be str, and an
  absent name is None. TFLM treats an absent name as an empty one.
  """
  if value is None:
    return b''
  if isinstance(value, str):
    return value.encode('utf-8')
  return bytes(value)


def _options(op: model_editor.Operator, options_type: type):
  """Return an operator's builtin options, checking their type.

  Raises:
    ValueError: If the operator lacks options of that type.
  """
  options = op.options
  if not isinstance(options, options_type):
    raise ValueError(f'{_describe(op)} has no {options_type.__name__[:-1]}')
  return options


def _resource_input(op: model_editor.Operator) -> model_editor.Tensor:
  """Return inputs[0] of a READ_VARIABLE or ASSIGN_VARIABLE operator.

  Raises:
    ValueError: If the operator lacks that input.
  """
  if not op.inputs or op.inputs[0] is None:
    raise ValueError(f'{_describe(op)} has no resource input')
  return op.inputs[0]


class _Context:
  """The state of one reordering pass over a model.

  The context holds the reordered operator list of each subgraph, the
  pending operators which may still be relocated, and what is known about
  resource variables.

  Operators and tensors are keyed by object identity. The model editor
  gives each subgraph its own tensor objects, so a tensor also identifies
  its subgraph.
  """

  def __init__(self,
               model: model_editor.Model,
               ops: FrozenSet[int],
               debug: bool = False) -> None:
    """Initialize the context.

    Args:
      model: The model to reorder. Its subgraphs are changed in place.
      ops: The BuiltinOperator values of the operators to reorder.
      debug: Whether to print each subgraph as it is reordered.

    Raises:
      ValueError: If a tensor has more than one producer in a subgraph.
    """
    self.model = model
    self.debug = debug
    self._ops_to_reorder = ops
    num_subgraphs = len(model.subgraphs)
    # The new operator list of each subgraph, built up in order.
    self._reordered: List[List[model_editor.Operator]] = [
        [] for _ in range(num_subgraphs)
    ]
    # Subgraphs being processed, to catch a subgraph that calls itself.
    self._in_progress: Set[_SubgraphIndex] = set()
    # The variables each processed subgraph assigns, including through the
    # subgraphs it calls, by subgraph index.
    self._assigned_vars: Dict[_SubgraphIndex, _VarIds] = {}
    # { output_tensor : pending operator } of each subgraph. Dicts keep
    # insertion order, so this is also the order operators were held.
    self._pending: List[Dict[model_editor.Tensor, model_editor.Operator]] = [
        {} for _ in range(num_subgraphs)
    ]
    # Operators don't know their subgraph, so record it for each.
    self._subgraph_of_op: Dict[model_editor.Operator, _SubgraphIndex] = {}
    for subgraph_index, subgraph in enumerate(model.subgraphs):
      produced: Set[model_editor.Tensor] = set()
      for op in subgraph.operators:
        self._subgraph_of_op[op] = subgraph_index
        for tensor in op.outputs:
          if tensor in produced:
            raise ValueError(f'tensor {tensor.name!r} has more than one '
                             f'producer in subgraph {subgraph_index}')
          produced.add(tensor)
    # { (container, shared_name) : variable } and { resource_tensor :
    # variable }; a resource tensor missing from the latter refers to an
    # unknown variable.
    self._vars_by_name: Dict[Tuple[bytes, bytes], _VarId] = {}
    self._vars_by_tensor: Dict[model_editor.Tensor, _VarId] = {}

  def subgraph_index(self, op: model_editor.Operator) -> _SubgraphIndex:
    """Return the index of the subgraph an operator belongs to."""
    return self._subgraph_of_op[op]

  # The reordered operator lists, and processing state

  def append(self, op: model_editor.Operator) -> None:
    """Place an operator next in its subgraph's new operator list."""
    self._reordered[self.subgraph_index(op)].append(op)

  def reordered(
      self, subgraph_index: _SubgraphIndex) -> List[model_editor.Operator]:
    return self._reordered[subgraph_index]

  def is_processed(self, subgraph_index: _SubgraphIndex) -> bool:
    return subgraph_index in self._assigned_vars

  def assigned_vars(self, subgraph_index: _SubgraphIndex) -> _VarIds:
    """Return the variables a processed subgraph assigns."""
    return self._assigned_vars[subgraph_index]

  def start_processing(self, subgraph_index: _SubgraphIndex) -> None:
    """Note that a subgraph is being processed.

    Raises:
      ValueError: If it is already, so it calls itself.
    """
    if subgraph_index in self._in_progress:
      raise ValueError(f'subgraph {subgraph_index} calls itself')
    self._in_progress.add(subgraph_index)

  def finish_processing(self, subgraph_index: _SubgraphIndex,
                        assigned: _VarIds) -> None:
    """Record a processed subgraph and the variables it assigns."""
    self._in_progress.remove(subgraph_index)
    self._assigned_vars[subgraph_index] = assigned

  def unreached_subgraphs(self) -> List[_SubgraphIndex]:
    return [
        index for index in range(len(self.model.subgraphs))
        if not self.is_processed(index)
    ]

  # Pending operators

  def is_to_reorder(self, op: model_editor.Operator) -> bool:
    """Return whether an operator is to be reordered.

    An operator with no outputs can't be pending, as it is placed when one
    of its outputs is first read.
    """
    return op.opcode in self._ops_to_reorder and len(op.outputs) > 0

  def add_pending(self, op: model_editor.Operator) -> None:
    """Hold an operator back until something reads any of its outputs.

    The operator is recorded under each of its output tensors, so a read
    of any one of them finds it.
    """
    pending = self._pending[self.subgraph_index(op)]
    for tensor in op.outputs:
      # __init__ checked that each tensor has a single producer.
      assert tensor not in pending
      pending[tensor] = op

  def remove_pending(self, op: model_editor.Operator) -> None:
    """Stop holding an operator, before it is placed.

    Its entries for all its outputs are removed, so reads of its other
    outputs no longer find it.
    """
    pending = self._pending[self.subgraph_index(op)]
    for tensor in op.outputs:
      assert pending[tensor] is op
      del pending[tensor]

  def is_pending(self, op: model_editor.Operator) -> bool:
    pending = self._pending[self.subgraph_index(op)]
    return pending.get(op.outputs[0]) is op

  def pending_producer(
      self, tensor: Optional[model_editor.Tensor],
      subgraph_index: _SubgraphIndex) -> Optional[model_editor.Operator]:
    """Return the pending operator producing a tensor, or None if none is."""
    if tensor is None:
      # an absent optional operator input
      return None
    return self._pending[subgraph_index].get(tensor)

  def pending_ops(
      self, subgraph_index: _SubgraphIndex) -> List[model_editor.Operator]:
    """Return a subgraph's pending operators, in the order they were held.

    Each operator is returned once, though it is recorded under each of
    its outputs. Operators are held in their original order, so this is
    their original order too.
    """
    # dict.fromkeys() drops repeats, keeping the first of each in order.
    # It is a copy, so the caller can place operators while iterating.
    return list(dict.fromkeys(self._pending[subgraph_index].values()))

  # Resource variables

  def create_var(self, container, shared_name,
                 resource_tensor: model_editor.Tensor) -> None:
    """Record the resource tensor a VAR_HANDLE operator outputs.

    VAR_HANDLE operators with the same container and shared name refer to
    the same variable, so they get the same id.
    """
    key = (_variable_name(container), _variable_name(shared_name))
    var = self._vars_by_name.setdefault(key, len(self._vars_by_name))
    self.set_var(resource_tensor, var)

  def var_of(self, resource_tensor: model_editor.Tensor) -> Optional[_VarId]:
    """Return the variable a resource tensor refers to, or None if unknown."""
    return self._vars_by_tensor.get(resource_tensor)

  def set_var(self, resource_tensor: model_editor.Tensor,
              var: _VarId) -> None:
    """Record the variable a resource tensor refers to.

    Raises:
      ValueError: If it is already known to refer to another variable, as
        when a subgraph is called with different variables in one input.
    """
    existing = self._vars_by_tensor.get(resource_tensor)
    if existing is not None and existing != var:
      raise ValueError(f'resource tensor {resource_tensor.name!r} refers to '
                       'more than one variable')
    self._vars_by_tensor[resource_tensor] = var

  def pass_vars(self, sources: List[Optional[model_editor.Tensor]],
                destinations: List[model_editor.Tensor]) -> None:
    """Give each destination tensor the variable of its source tensor.

    Used where tensors are passed on unchanged: from an IF or WHILE's
    inputs to a called subgraph's inputs. Sources and destinations pair
    up in order, and sources that are not known resource tensors are
    skipped.
    """
    for source, destination in zip(sources, destinations):
      var = None if source is None else self.var_of(source)
      if var is not None:
        self.set_var(destination, var)

  def may_be_assigned(self, read_op: model_editor.Operator,
                      assigned: _VarIds) -> bool:
    """Return whether a READ_VARIABLE may read one of assigned variables."""
    if not assigned:
      return False
    var = self.var_of(_resource_input(read_op))
    return var is None or _ANY_VAR in assigned or var in assigned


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
  stack: List[Tuple[model_editor.Operator,
                    Iterator[Optional[model_editor.Tensor]]]] = [
                        (op, iter(op.inputs))
                    ]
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


def _place_pending_reads(context: _Context, op: model_editor.Operator,
                         assigned: _VarIds) -> None:
  """Place the pending reads of variables an operator assigns, before it.

  The reads are placed in their original order, so they still read the
  values from before op assigns the variables.
  """
  for pending in context.pending_ops(context.subgraph_index(op)):
    if (pending.opcode == _Op.READ_VARIABLE and context.is_pending(pending)
        and context.may_be_assigned(pending, assigned)):
      _place_pending(context, pending)


# Processing operators and subgraphs


def _process_operator(context: _Context,
                      op: model_editor.Operator) -> _VarIds:
  """Handle the next operator of its subgraph, in original order.

  Operators that may assign variables are placed now, after the pending
  reads of those variables. Other operators are held back if they are to
  be reordered, or else placed now.

  Returns:
    The variables the operator assigns, if any.
  """
  opcode = op.opcode

  if opcode == _Op.ASSIGN_VARIABLE:
    var = context.var_of(_resource_input(op))
    assigned = {_ANY_VAR if var is None else var}
    _place_pending_reads(context, op, assigned)
    _place(context, op)
    return assigned

  if opcode == _Op.CALL_ONCE:
    options = _options(op, tflite.CallOnceOptionsT)
    assigned = _process_subgraph(context, options.initSubgraphIndex)
    _place_pending_reads(context, op, assigned)
    _place(context, op)
    return assigned

  if opcode == _Op.IF:
    options = _options(op, tflite.IfOptionsT)
    branches = [
        context.model.subgraphs[options.thenSubgraphIndex],
        context.model.subgraphs[options.elseSubgraphIndex],
    ]
    # inputs[0] is the condition; the rest are the branch subgraph inputs.
    for branch in branches:
      context.pass_vars(op.inputs[1:], branch.inputs)
    assigned = (_process_subgraph(context, options.thenSubgraphIndex)
                | _process_subgraph(context, options.elseSubgraphIndex))
    # An IF output refers to a variable when both branches output it.
    for index, tensor in enumerate(op.outputs):
      branch_vars = {
          context.var_of(branch.outputs[index])
          for branch in branches
          if index < len(branch.outputs)
      }
      if len(branch_vars) == 1 and None not in branch_vars:
        context.set_var(tensor, branch_vars.pop())
    _place_pending_reads(context, op, assigned)
    _place(context, op)
    return assigned

  if opcode == _Op.WHILE:
    options = _options(op, tflite.WhileOptionsT)
    cond = context.model.subgraphs[options.condSubgraphIndex]
    body = context.model.subgraphs[options.bodySubgraphIndex]
    # The WHILE inputs are the inputs of both the cond and body subgraphs.
    context.pass_vars(op.inputs, cond.inputs)
    context.pass_vars(op.inputs, body.inputs)
    assigned = (_process_subgraph(context, options.condSubgraphIndex)
                | _process_subgraph(context, options.bodySubgraphIndex))
    # A WHILE output refers to a variable when the body passes the
    # matching input through, so every iteration has the same variable.
    for index, tensor in enumerate(op.outputs):
      if index < len(op.inputs) and index < len(body.outputs):
        source = op.inputs[index]
        var = None if source is None else context.var_of(source)
        if var is not None and context.var_of(body.outputs[index]) == var:
          context.set_var(tensor, var)
    _place_pending_reads(context, op, assigned)
    _place(context, op)
    return assigned

  if opcode == _Op.VAR_HANDLE:
    if len(op.outputs) != 1:
      raise ValueError(f'{_describe(op)} does not have one output')
    options = _options(op, tflite.VarHandleOptionsT)
    context.create_var(options.container, options.sharedName, op.outputs[0])

  # Any other operator, including VAR_HANDLE and READ_VARIABLE. This
  # includes custom operators, such as DECODE, which are taken to be
  # benign: to have no effect beyond writing their outputs.
  if context.is_to_reorder(op):
    context.add_pending(op)
  else:
    _place(context, op)
  return set()


def _dump_ops(ops: List[model_editor.Operator],
              subgraph_index: _SubgraphIndex) -> None:
  """Print an operator list, for debugging."""
  for index, op in enumerate(ops):
    print(f'op#{index} subgraph#{subgraph_index} {op.opcode_name}')


def _process_subgraph(context: _Context,
                      subgraph_index: _SubgraphIndex) -> _VarIds:
  """Reorder a subgraph's operators, and those of the subgraphs it calls.

  A subgraph is reordered once; later calls return what was learned the
  first time.

  Returns:
    The variables the subgraph assigns, including through the subgraphs
    it calls.

  Raises:
    ValueError: If the subgraph calls itself, directly or not.
  """
  if context.is_processed(subgraph_index):
    return context.assigned_vars(subgraph_index)
  if context.debug:
    print(f'processing subgraph {subgraph_index}')
  context.start_processing(subgraph_index)

  assigned: _VarIds = set()
  subgraph = context.model.subgraphs[subgraph_index]

  # Walk the original operator list; the new one is built in the context.
  for op in subgraph.operators:
    assigned |= _process_operator(context, op)

  # Place the operators still pending: first those producing the
  # subgraph's outputs, in output order, then any whose outputs nothing
  # reads, in their original order. Placing one can place others it
  # reads, so check each is still pending.
  for tensor in subgraph.outputs:
    producer = context.pending_producer(tensor, subgraph_index)
    if producer is not None:
      _place_pending(context, producer)
  for op in context.pending_ops(subgraph_index):
    if context.is_pending(op):
      _place_pending(context, op)

  # Every operator must be placed exactly once.
  reordered = context.reordered(subgraph_index)
  assert len(reordered) == len(subgraph.operators)
  subgraph.operators = list(reordered)

  context.finish_processing(subgraph_index, assigned)

  if context.debug:
    print(f'finished subgraph {subgraph_index}: assigns {sorted(assigned)}')
    _dump_ops(reordered, subgraph_index)
  return assigned


def _op_names_to_values(op_names: List[str]) -> FrozenSet[int]:
  """Convert operator names to BuiltinOperator values, ignoring case.

  Raises:
    ValueError: If no name is given, a name is not a builtin operator, or
      a name is of an operator that is never moved.
  """
  if not op_names:
    raise ValueError('no operators to reorder')
  op_values = set()
  builtin_operators = vars(tflite.BuiltinOperator)
  for name in op_names:
    value = builtin_operators.get(name.upper())
    if value is None:
      raise ValueError(f'unknown operator: {name}')
    if value in _NEVER_MOVED:
      raise ValueError(f'operator cannot be reordered: {name}')
    op_values.add(value)
  return frozenset(op_values)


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
    debug: Whether to print each subgraph as it is reordered, and the
      subgraphs left as they are because no operator reaches them.

  Raises:
    ValueError: If no name is given, a name is not a builtin operator or
      is one of IF, WHILE, CALL_ONCE and ASSIGN_VARIABLE, which are never
      moved, or the model is not valid.
  """
  context = _Context(model, _op_names_to_values(op_names), debug)
  # Subgraph 0 is the main subgraph; the others are reached through the
  # operators that call them.
  _ = _process_subgraph(context, 0)
  if debug:
    unreached = context.unreached_subgraphs()
    if unreached:
      print(f'subgraphs not reached, left as they are: {unreached}')


def reorder(buffer: bytes, op_names: List[str], debug: bool = False) -> bytes:
  """Reorder the named operators in a .tflite flatbuffer.

  See reorder_model() for the arguments, and how operators are moved.

  Returns:
    The reordered model, with its buffer data aligned as the schema requires.
  """
  model = model_editor.read(buffer)
  reorder_model(model, op_names, debug)
  # read() keeps every buffer, including those of metadata, and build()
  # writes the metadata again into new buffers. Drop the buffers no tensor
  # uses, so the old metadata buffers are not kept as well.
  model_editor.prune_buffers(model)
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
      required=True,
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
