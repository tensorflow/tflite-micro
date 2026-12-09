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
"""Tests for DECODE operator custom registrations backed by Python."""

import gc
import numpy as np
import unittest
import weakref

from tflite_micro.python.tflite_micro import runtime
from tflite_micro.tensorflow.lite.micro.python import (
  schema_py_generated as tflite,
)
from tflite_micro.tensorflow.lite.micro.tools import model_editor

_DecodeState = runtime.Interpreter.DecodeState

_CUSTOM_TYPE = _DecodeState.kDcmTypeCustomFirst
_SHAPE = (4,)
_ENCODED = np.array([1, 2, 3, 4], dtype=np.uint8)
_SCALE = 10.0
# Offset of the scale, a little-endian float32, in the DCM's type-defined bytes
_SCALE_OFFSET = 4
_SCALE_DTYPE = np.dtype("<f4")
_ARENA_SIZE = 65536
_ALT_MEMORY_SIZE = 1024


def _build_model(decode_type=_CUSTOM_TYPE):
  """Model computing y = x + DECODE(encoded, ancillary).

  The ancillary tensor holds only the Decode Common Metadata, of type
  `decode_type` and version 1, with _SCALE stored at _SCALE_OFFSET.
  """
  dcm = np.zeros(_DecodeState.kDcmSizeInBytes, dtype=np.uint8)
  dcm[0] = decode_type
  dcm[1] = 1
  scale = np.array(_SCALE, dtype=_SCALE_DTYPE).tobytes()
  dcm[_SCALE_OFFSET : _SCALE_OFFSET + len(scale)] = np.frombuffer(
    scale, dtype=np.uint8
  )

  x = model_editor.Tensor(shape=_SHAPE, dtype=tflite.TensorType.FLOAT32)
  encoded = model_editor.Tensor(
    shape=_SHAPE, dtype=tflite.TensorType.UINT8, data=_ENCODED, name="encoded"
  )
  ancillary = model_editor.Tensor(
    shape=dcm.shape, dtype=tflite.TensorType.UINT8, data=dcm, name="ancillary"
  )
  decoded = model_editor.Tensor(
    shape=_SHAPE, dtype=tflite.TensorType.FLOAT32, name="decoded"
  )
  y = model_editor.Tensor(shape=_SHAPE, dtype=tflite.TensorType.FLOAT32)

  subgraph = model_editor.Subgraph(
    tensors=[encoded, ancillary],
    operators=[
      model_editor.Operator(
        opcode=tflite.BuiltinOperator.CUSTOM,
        custom_code="TFLM_DECODE",
        inputs=[encoded, ancillary],
        outputs=[decoded],
      ),
      model_editor.Operator(
        opcode=tflite.BuiltinOperator.ADD,
        inputs=[x, decoded],
        outputs=[y],
      ),
    ],
    inputs=[x],
    outputs=[y],
  )
  model = model_editor.Model(subgraphs=[subgraph])
  return bytes(model.build())


class ScaleDecodeState(_DecodeState):
  """Decodes by scaling the encoded values by the scale stored in the DCM.

  Records its calls.
  """

  instances = []

  def __init__(self):
    self.setup_calls = []
    self.decode_calls = 0
    self.scale = None
    ScaleDecodeState.instances.append(self)

  def setup(self, input, ancillary, output):
    self.setup_calls.append((input, ancillary, output))
    self.scale = np.frombuffer(
      ancillary["tensor_data"].tobytes(),
      dtype=_SCALE_DTYPE,
      count=1,
      offset=_SCALE_OFFSET,
    )[0]

  def decode(self, input, ancillary, output):
    self.decode_calls += 1
    encoded = input["tensor_data"].astype(np.float32)
    output["tensor_data"][:] = encoded * self.scale


class SetupError(Exception):
  pass


class DecodeError(Exception):
  pass


class SetupRaises(ScaleDecodeState):
  def setup(self, input, ancillary, output):
    raise SetupError("setup failed")


class DecodeRaises(ScaleDecodeState):
  def decode(self, input, ancillary, output):
    raise DecodeError("decode failed")


class WritesToInput(ScaleDecodeState):
  def decode(self, input, ancillary, output):
    input["tensor_data"][0] = 0


class ReplacesOutput(ScaleDecodeState):
  def decode(self, input, ancillary, output):
    output["tensor_data"] = np.zeros(_SHAPE, dtype=np.float32)


def _interpreter(registrations, model=None, alt_memory_size=0):
  return runtime.Interpreter.from_bytes(
    model if model is not None else _build_model(),
    arena_size=_ARENA_SIZE,
    alt_decompression_memory_size=alt_memory_size,
    decode_custom_registrations=registrations,
  )


class DecodeCustomTest(unittest.TestCase):
  def setUp(self):
    ScaleDecodeState.instances.clear()

  def _check_invoke(self, interpreter):
    x = np.array([0.5, 1.5, 2.5, 3.5], dtype=np.float32)
    interpreter.set_input(x, 0)
    interpreter.invoke()
    np.testing.assert_array_equal(
      interpreter.get_output(0), x + _ENCODED.astype(np.float32) * _SCALE
    )

  def test_decode(self):
    interpreter = _interpreter({_CUSTOM_TYPE: ScaleDecodeState})
    self._check_invoke(interpreter)

    self.assertEqual(len(ScaleDecodeState.instances), 1)
    state = ScaleDecodeState.instances[0]
    self.assertEqual(len(state.setup_calls), 1)
    input, ancillary, output = state.setup_calls[0]
    self.assertIs(input["dtype"], np.uint8)
    np.testing.assert_array_equal(input["shape"], _SHAPE)
    np.testing.assert_array_equal(input["tensor_data"], _ENCODED)
    self.assertIs(ancillary["dtype"], np.uint8)
    np.testing.assert_array_equal(
      ancillary["shape"], (_DecodeState.kDcmSizeInBytes,)
    )
    self.assertEqual(_DecodeState.type(ancillary), _CUSTOM_TYPE)
    self.assertEqual(_DecodeState.version(ancillary), 1)
    self.assertEqual(state.scale, _SCALE)
    self.assertIs(output["dtype"], np.float32)
    np.testing.assert_array_equal(output["shape"], _SHAPE)
    self.assertIsNone(output["tensor_data"])

    self._check_invoke(interpreter)
    self.assertEqual(state.decode_calls, 2)

  def test_decode_alt_memory(self):
    interpreter = _interpreter(
      {_CUSTOM_TYPE: ScaleDecodeState}, alt_memory_size=_ALT_MEMORY_SIZE
    )
    self._check_invoke(interpreter)

  def test_last_custom_type(self):
    last = _DecodeState.kDcmTypeCustomLast
    interpreter = _interpreter(
      {_CUSTOM_TYPE: DecodeRaises, last: ScaleDecodeState},
      model=_build_model(last),
    )
    self._check_invoke(interpreter)

  def test_unregistered_type(self):
    with self.assertRaises(RuntimeError):
      _interpreter({_CUSTOM_TYPE + 1: ScaleDecodeState})
    with self.assertRaises(RuntimeError):
      _interpreter(None)

  def test_setup_exception(self):
    with self.assertRaisesRegex(SetupError, "setup failed"):
      _interpreter({_CUSTOM_TYPE: SetupRaises})

  def test_decode_exception(self):
    interpreter = _interpreter({_CUSTOM_TYPE: DecodeRaises})
    interpreter.set_input(np.zeros(_SHAPE, dtype=np.float32), 0)
    with self.assertRaisesRegex(DecodeError, "decode failed"):
      interpreter.invoke()

  def test_tensors_immutable(self):
    _interpreter({_CUSTOM_TYPE: ScaleDecodeState})
    input, ancillary, output = ScaleDecodeState.instances[0].setup_calls[0]
    for tensor in (input, ancillary, output):
      for key in ("dtype", "shape", "tensor_data"):
        with self.subTest(key=key):
          with self.assertRaises(TypeError):
            tensor[key] = None
      with self.assertRaises(ValueError):
        tensor["shape"][0] = 0

  def test_output_not_replaceable(self):
    interpreter = _interpreter({_CUSTOM_TYPE: ReplacesOutput})
    interpreter.set_input(np.zeros(_SHAPE, dtype=np.float32), 0)
    with self.assertRaises(TypeError):
      interpreter.invoke()

  def test_inputs_read_only(self):
    interpreter = _interpreter({_CUSTOM_TYPE: WritesToInput})
    interpreter.set_input(np.zeros(_SHAPE, dtype=np.float32), 0)
    with self.assertRaises(ValueError):
      interpreter.invoke()

  def test_instances_released(self):
    interpreter = _interpreter({_CUSTOM_TYPE: ScaleDecodeState})
    self._check_invoke(interpreter)
    state = weakref.ref(ScaleDecodeState.instances.pop())
    self.assertIsNotNone(state())
    del interpreter
    gc.collect()
    self.assertIsNone(state())

  def test_invalid_registrations(self):
    for registrations in (
      [ScaleDecodeState],  # not a dict
      {_CUSTOM_TYPE - 1: ScaleDecodeState},  # type below the custom range
      {_DecodeState.kDcmTypeCustomLast + 1: ScaleDecodeState},  # type too high
      {True: ScaleDecodeState},  # bool type, though bool is an int subclass
      {str(_CUSTOM_TYPE): ScaleDecodeState},  # str type, not an int
      {_CUSTOM_TYPE: ScaleDecodeState()},  # instance, not a class
      {_CUSTOM_TYPE: object},  # class not derived from DecodeState
    ):
      with self.subTest(registrations=registrations):
        with self.assertRaises(ValueError):
          _interpreter(registrations)

  def test_abstract(self):

    class Incomplete(_DecodeState):
      def setup(self, input, ancillary, output):
        pass

    with self.assertRaises(TypeError):
      Incomplete()


if __name__ == "__main__":
  unittest.main()
