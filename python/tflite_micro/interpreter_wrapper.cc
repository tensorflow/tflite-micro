/* Copyright 2022 The TensorFlow Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "python/tflite_micro/interpreter_wrapper.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <memory>
#include <new>
#include <utility>
#include <vector>

#include "tensorflow/lite/micro/micro_allocator.h"
#include "tensorflow/lite/micro/micro_utils.h"

// Disallow Numpy 1.7 deprecated symbols.
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
// See https://numpy.org/doc/1.16/reference/c-api.array.html#importing-the-api
#define NO_IMPORT_ARRAY
#define PY_ARRAY_UNIQUE_SYMBOL tflite_micro_python_interpreter_array_api
#include <numpy/arrayobject.h>
#include <pybind11/pybind11.h>

#include "python/tflite_micro/compression_utils.h"
#include "python/tflite_micro/numpy_utils.h"
#include "python/tflite_micro/pybind11_lib.h"
#include "python/tflite_micro/python_ops_resolver.h"
#include "python/tflite_micro/python_utils.h"
#include "python/tflite_micro/shared_library.h"
#include "tensorflow/lite/micro/kernels/decode_state.h"
#include "tensorflow/lite/micro/micro_common.h"
#include "tensorflow/lite/micro/micro_context.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/recording_micro_allocator.h"

namespace tflite {
namespace {
// This function looks up the registerer symbol based on the string name
// `registerer_name`. A registerer in this case is a function that calls the
// `AddCustom` API of `PythonOpsResolver` for custom ops that need to be
// registered with the interpreter.
bool AddCustomOpRegistererByName(const char* registerer_name,
                                 tflite::PythonOpsResolver* resolver) {
  // Registerer functions take a pointer to a PythonOpsResolver as an input
  // parameter and return TfLiteStatus.
  typedef bool (*RegistererFunctionType)(tflite::PythonOpsResolver*);

  // Look for the Registerer function by name.
  RegistererFunctionType registerer = reinterpret_cast<RegistererFunctionType>(
      SharedLibrary::GetSymbol(registerer_name));

  // Fail in an informative way if the function was not found.
  if (registerer == nullptr) {
    MicroPrintf("Looking up symbol '%s' failed with error '%s'.",
                registerer_name, SharedLibrary::GetError());
    return false;
  }

  // Call the registerer with the resolver.
  if (!registerer(resolver)) {
    MicroPrintf(
        "%s failed to register op. Check that total number of "
        "ops doesn't exceed the maximum allowed by PythonOpsResolver.",
        registerer_name);
    return false;
  }

  return true;
}

PyObject* PyArrayFromFloatVector(const float* data, npy_intp size) {
  void* pydata = malloc(size * sizeof(float));
  memcpy(pydata, data, size * sizeof(float));
  PyObject* obj = PyArray_SimpleNewFromData(1, &size, NPY_FLOAT32, pydata);
  PyArray_ENABLEFLAGS(reinterpret_cast<PyArrayObject*>(obj), NPY_ARRAY_OWNDATA);
  return obj;
}

PyObject* PyArrayFromIntVector(const int* data, npy_intp size) {
  void* pydata = malloc(size * sizeof(int));
  memcpy(pydata, data, size * sizeof(int));
  PyObject* obj = PyArray_SimpleNewFromData(1, &size, NPY_INT32, pydata);
  PyArray_ENABLEFLAGS(reinterpret_cast<PyArrayObject*>(obj), NPY_ARRAY_OWNDATA);
  return obj;
}

// Check if the tensor is valid for TFLM
bool CheckTensor(const TfLiteTensor* tensor) {
  if (tensor == nullptr) {
    PyErr_SetString(PyExc_IndexError,
                    "Tensor is out of bound, please check tensor index.");
    return false;
  }

  if (tensor->type == kTfLiteString || tensor->type == kTfLiteResource ||
      tensor->type == kTfLiteVariant) {
    PyErr_SetString(PyExc_ValueError,
                    "TFLM doesn't support strings, resource variables, or "
                    "variants as outputs.");
    return false;
  }

  int py_type_num = TfLiteTypeToPyArrayType(tensor->type);
  if (py_type_num == NPY_NOTYPE) {
    PyErr_SetString(PyExc_ValueError, "Unknown tensor type.");
    return false;
  }

  if (tensor->bytes == 0 && tensor->data.data != nullptr) {
    PyErr_SetString(PyExc_ValueError, "Invalid tensor size of 0.");
    return false;
  }

  if (tensor->bytes > 0 && tensor->data.data == nullptr) {
    PyErr_SetString(PyExc_ValueError, "Null tensor pointer.");
    return false;
  }
  return true;
}

// Throws the pending Python exception if there is one, otherwise a
// RuntimeError with `error_message`. Lets an exception raised by a Python
// DecodeState reach the caller unchanged.
[[noreturn]] void ThrowPendingOrRuntimeError(const char* error_message) {
  if (PyErr_Occurred()) {
    throw pybind11::error_already_set();
  }
  ThrowRuntimeError(error_message);
}

// Returns a new numpy array holding a copy of the tensor data at `data`, which
// is `bytes` long. The array has the tensor's shape and numpy type when they
// account for exactly `bytes`; otherwise (packed sub-byte types, types numpy
// lacks) it is a 1-D uint8 array of the raw bytes.
py::object NewTensorArray(TfLiteType type, const TfLiteIntArray* dims,
                          const void* data, size_t bytes, bool writeable) {
  PyObject* array = nullptr;
  const int py_type = TfLiteTypeToPyArrayType(type);
  if (py_type != NPY_NOTYPE && py_type != NPY_USERDEF &&
      py_type != NPY_OBJECT && py_type != NPY_STRING) {
    std::vector<npy_intp> shape(dims->data, dims->data + dims->size);
    array = PyArray_SimpleNew(shape.size(), shape.data(), py_type);
    if (array == nullptr) {
      throw pybind11::error_already_set();
    }
    if (static_cast<size_t>(
            PyArray_NBYTES(reinterpret_cast<PyArrayObject*>(array))) != bytes) {
      Py_DECREF(array);
      array = nullptr;
    }
  }
  if (array == nullptr) {
    npy_intp size = static_cast<npy_intp>(bytes);
    array = PyArray_SimpleNew(1, &size, NPY_UINT8);
    if (array == nullptr) {
      throw pybind11::error_already_set();
    }
  }

  PyArrayObject* np_array = reinterpret_cast<PyArrayObject*>(array);
  std::memcpy(PyArray_DATA(np_array), data, bytes);
  if (!writeable) {
    PyArray_CLEARFLAGS(np_array, NPY_ARRAY_WRITEABLE);
  }
  return py::reinterpret_steal<py::object>(array);
}

// Reference counting for the tensor details below:
// The Python C API functions that create objects (PyArray_*, PyLong_*,
// PyDict_New, ...) return a new reference, which the caller must release.
// PyDict_SetItemString does not take over the reference to the value it is
// given; the dict adds its own. So storing a newly created object in a dict
// with PyDict_SetItemString, and not releasing it afterwards, leaks a reference
// and the object can never be freed. To avoid such leaks, the details are
// built as pybind11 objects: StealOrThrow and py::reinterpret_steal take over
// each new reference, py::dict assignment adds the dict's own reference, and
// the pybind11 object releases its reference when it goes out of scope.

// Takes over the new reference `obj` as a py::object, or throws the pending
// Python exception if `obj` is null.
py::object StealOrThrow(PyObject* obj) {
  if (obj == nullptr) {
    throw pybind11::error_already_set();
  }
  return py::reinterpret_steal<py::object>(obj);
}

// Returns the numpy type object for `type`, or None if numpy has no such type.
py::object NumpyType(TfLiteType type) {
  PyObject* dtype = PyArray_TypeObjectFromType(TfLiteTypeToPyArrayType(type));
  if (dtype == nullptr) {
    PyErr_Clear();
    return py::none();
  }
  // PyArray_TypeObjectFromType returns a new reference.
  return py::reinterpret_steal<py::object>(dtype);
}

// Returns a dict describing a tensor, with the keys:
//   "dtype": the tensor's numpy type, or None if numpy has no such type.
//   "shape": a numpy int32 array of the tensor's dimensions.
//   "tensor_data": `tensor_data`.
py::dict NewTensorDetailsDict(TfLiteType type, const TfLiteIntArray* dims,
                              py::object tensor_data) {
  py::dict details;
  details["dtype"] = NumpyType(type);
  details["shape"] = StealOrThrow(PyArrayFromIntVector(dims->data, dims->size));
  details["tensor_data"] = tensor_data;
  return details;
}

// Returns a read-only mapping of the NewTensorDetailsDict keys, whose "shape"
// array is also read-only.
py::object NewReadOnlyTensorDetails(TfLiteType type, const TfLiteIntArray* dims,
                                    py::object tensor_data) {
  py::dict details = NewTensorDetailsDict(type, dims, tensor_data);
  PyArray_CLEARFLAGS(reinterpret_cast<PyArrayObject*>(details["shape"].ptr()),
                     NPY_ARRAY_WRITEABLE);
  // The proxy holds its own reference to `details`, which keeps the dict alive
  // after `details` releases its reference here.
  return StealOrThrow(PyDictProxy_New(details.ptr()));
}

// Create a python dictionary object that contains the general (can be
// channel-wise quantized) affine quantization information about the tensor.
py::dict GetTensorQuantizationParameters(const TfLiteTensor* tensor) {
  const TfLiteQuantization quantization = tensor->quantization;
  float* scales_data = nullptr;
  int32_t* zero_points_data = nullptr;
  int32_t scales_size = 0;
  int32_t zero_points_size = 0;
  int32_t quantized_dimension = 0;
  if (quantization.type == kTfLiteAffineQuantization) {
    const TfLiteAffineQuantization* q_params =
        reinterpret_cast<const TfLiteAffineQuantization*>(quantization.params);
    if (q_params->scale) {
      scales_data = q_params->scale->data;
      scales_size = q_params->scale->size;
    }
    if (q_params->zero_point) {
      zero_points_data = q_params->zero_point->data;
      zero_points_size = q_params->zero_point->size;
    }
    quantized_dimension = q_params->quantized_dimension;
  }

  py::dict result;
  result["scales"] =
      StealOrThrow(PyArrayFromFloatVector(scales_data, scales_size));
  result["zero_points"] =
      StealOrThrow(PyArrayFromIntVector(zero_points_data, zero_points_size));
  result["quantized_dimension"] = py::int_(quantized_dimension);
  return result;
}

PyObject* GetTensorDetails(const TfLiteTensor* tensor) {
  if (!CheckTensor(tensor)) {
    return nullptr;
  }

  py::dict result;
  result["dtype"] = NumpyType(tensor->type);
  result["shape"] = StealOrThrow(
      PyArrayFromIntVector(tensor->dims->data, tensor->dims->size));
  result["quantization_parameters"] = GetTensorQuantizationParameters(tensor);
  // Hand the dict's reference to the caller.
  return result.release().ptr();
}

PyObject* GetEvalTensorDetails(const TfLiteEvalTensor* eval_tensor) {
  py::object tensor_data = NewTensorArray(eval_tensor->type, eval_tensor->dims,
                                          eval_tensor->data.data,
                                          EvalTensorBytes(eval_tensor), true);
  // As before, a scalar tensor's data is returned as a numpy scalar:
  // PyArray_Return converts the 0-d array and steals its reference.
  tensor_data = StealOrThrow(PyArray_Return(
      reinterpret_cast<PyArrayObject*>(tensor_data.release().ptr())));
  // Hand the dict's reference to the caller.
  return NewTensorDetailsDict(eval_tensor->type, eval_tensor->dims, tensor_data)
      .release()
      .ptr();
}

// A DecodeState that forwards Setup and Decode to the `setup` and `decode`
// methods of a Python Interpreter.DecodeState instance. Each tensor is passed
// as a read-only mapping (see NewReadOnlyTensorDetails) whose "tensor_data" is
// a numpy array holding a copy of the tensor data, so Python cannot keep a
// reference into the arena. The output array passed to `decode` is the only
// writable one, and is copied back into the output tensor after `decode`
// returns.
class PythonDecodeState : public DecodeState {
 public:
  PythonDecodeState(const TfLiteContext* context,
                    MicroProfilerInterface* profiler, py::object instance)
      : DecodeState(context, profiler), instance_(std::move(instance)) {}

  TfLiteStatus Setup(const TfLiteTensor& input, const TfLiteTensor& ancillary,
                     const TfLiteTensor& output) override {
    try {
      // The output may not have memory yet, so its "tensor_data" is None.
      instance_.attr("setup")(
          ToDetails(input), ToDetails(ancillary),
          NewReadOnlyTensorDetails(output.type, output.dims, py::none()));
    } catch (pybind11::error_already_set& e) {
      e.restore();
      MicroPrintf("Python DecodeState.setup failed");
      return kTfLiteError;
    }
    return kTfLiteOk;
  }

  TfLiteStatus Decode(const TfLiteEvalTensor& input,
                      const TfLiteEvalTensor& ancillary,
                      const TfLiteEvalTensor& output) override {
    try {
      const size_t output_bytes = EvalTensorBytes(&output);
      py::object output_data = NewTensorArray(
          output.type, output.dims, output.data.data, output_bytes, true);
      instance_.attr("decode")(
          ToDetails(input), ToDetails(ancillary),
          NewReadOnlyTensorDetails(output.type, output.dims, output_data));

      PyArrayObject* np_output =
          reinterpret_cast<PyArrayObject*>(output_data.ptr());
      if (static_cast<size_t>(PyArray_NBYTES(np_output)) != output_bytes ||
          !PyArray_IS_C_CONTIGUOUS(np_output)) {
        PyErr_SetString(PyExc_RuntimeError,
                        "DecodeState.decode changed the size or layout of "
                        "the output array");
        throw pybind11::error_already_set();
      }
      std::memcpy(output.data.data, PyArray_DATA(np_output), output_bytes);
    } catch (pybind11::error_already_set& e) {
      e.restore();
      MicroPrintf("Python DecodeState.decode failed");
      return kTfLiteError;
    }
    return kTfLiteOk;
  }

 private:
  static py::object ToDetails(const TfLiteTensor& tensor) {
    return NewReadOnlyTensorDetails(
        tensor.type, tensor.dims,
        NewTensorArray(tensor.type, tensor.dims, tensor.data.data, tensor.bytes,
                       false));
  }

  static py::object ToDetails(const TfLiteEvalTensor& tensor) {
    return NewReadOnlyTensorDetails(
        tensor.type, tensor.dims,
        NewTensorArray(tensor.type, tensor.dims, tensor.data.data,
                       EvalTensorBytes(&tensor), false));
  }

  // The Python Interpreter.DecodeState instance.
  const py::object instance_;

  TF_LITE_REMOVE_VIRTUAL_DELETE
};

}  // namespace

// The DECODE operator custom registrations of one InterpreterWrapper, each
// backed by a Python Interpreter.DecodeState subclass. Owns the registration
// array given to the MicroInterpreter and the PythonDecodeState objects it
// creates, so it must outlive the MicroInterpreter.
class PythonDecodeRegistrations {
 public:
  // `registrations` is a dict mapping each custom DCM type to a Python
  // Interpreter.DecodeState subclass, as validated by runtime.py.
  explicit PythonDecodeRegistrations(PyObject* registrations) {
    py::dict dict = py::reinterpret_borrow<py::dict>(registrations);
    for (auto item : dict) {
      registrations_.push_back({CreateState, item.first.cast<uint8_t>()});
      classes_.push_back(py::reinterpret_borrow<py::object>(item.second));
    }
    Instances().push_back(this);
  }

  ~PythonDecodeRegistrations() {
    auto& instances = Instances();
    instances.erase(std::remove(instances.begin(), instances.end(), this),
                    instances.end());
  }

  PythonDecodeRegistrations(const PythonDecodeRegistrations&) = delete;
  PythonDecodeRegistrations& operator=(const PythonDecodeRegistrations&) =
      delete;

  const MicroContext::CustomDecodeRegistration* data() const {
    return registrations_.data();
  }
  size_t size() const { return registrations_.size(); }

 private:
  // The CustomDecodeRegistration create_state function. It has no user data
  // argument, so the PythonDecodeRegistrations and the Python class are
  // found from the address of `registration` within the registration array.
  static DecodeState* CreateState(
      const MicroContext::CustomDecodeRegistration& registration,
      const TfLiteContext& context, MicroProfilerInterface* profiler) {
    for (PythonDecodeRegistrations* owner : Instances()) {
      const MicroContext::CustomDecodeRegistration* begin = owner->data();
      if (&registration >= begin && &registration < begin + owner->size()) {
        return owner->CreateStateAt(&registration - begin, context, profiler);
      }
    }
    MicroPrintf("Unknown custom decode registration for type %u",
                registration.type);
    return nullptr;
  }

  DecodeState* CreateStateAt(size_t index, const TfLiteContext& context,
                             MicroProfilerInterface* profiler) {
    py::object instance;
    try {
      instance = classes_[index]();
    } catch (pybind11::error_already_set& e) {
      e.restore();
      MicroPrintf("Failed to create Python DecodeState for type %u",
                  registrations_[index].type);
      return nullptr;
    }

    // Allocated on the heap rather than in the arena, so that the destructor
    // runs and releases the Python instance.
    StatePtr state(new (std::nothrow) PythonDecodeState(&context, profiler,
                                                        std::move(instance)));
    if (state == nullptr) {
      PyErr_NoMemory();
      MicroPrintf("Failed to allocate Python DecodeState for type %u",
                  registrations_[index].type);
      return nullptr;
    }
    states_.push_back(std::move(state));
    return states_.back().get();
  }

  // TF_LITE_REMOVE_VIRTUAL_DELETE can make the class's operator delete a
  // no-op, so destroy the state and free its memory explicitly.
  struct StateDeleter {
    void operator()(PythonDecodeState* state) const {
      state->~PythonDecodeState();
      ::operator delete(state);
    }
  };
  using StatePtr = std::unique_ptr<PythonDecodeState, StateDeleter>;

  // Every live PythonDecodeRegistrations. Accessed only with the GIL held.
  static std::vector<PythonDecodeRegistrations*>& Instances() {
    static auto* instances = new std::vector<PythonDecodeRegistrations*>;
    return *instances;
  }

  std::vector<MicroContext::CustomDecodeRegistration> registrations_;
  // The Python class for each element of `registrations_`.
  std::vector<py::object> classes_;
  // The states created for the MicroInterpreter, which holds pointers to them.
  std::vector<StatePtr> states_;
};

InterpreterWrapper::~InterpreterWrapper() {
  // We don't use a unique_ptr for the interpreter because we need to call its
  // destructor before we call Py_DECREF(model_). This ensures that the model
  // is still in scope when MicroGraph:FreeSubgraphs() is called. Otherwise,
  // a segmentation fault could occur.
  if (interpreter_ != nullptr) {
    delete interpreter_;
  }

  // Undo any references incremented
  Py_DECREF(model_);
}

InterpreterWrapper::InterpreterWrapper(
    PyObject* model_data, const std::vector<std::string>& registerers_by_name,
    size_t arena_size, int num_resource_variables, InterpreterConfig config,
    size_t alt_decompression_memory_size, PyObject* decode_custom_registrations)
    : memory_arena_(new uint8_t[arena_size]),
      alt_decompression_memory_(alt_decompression_memory_size > 0
                                    ? new uint8_t[alt_decompression_memory_size]
                                    : nullptr),
      alt_decompression_region_{alt_decompression_memory_.get(),
                                alt_decompression_memory_size} {
  interpreter_ = nullptr;

  // This must be called before using any PyArray_* APIs. It essentially sets
  // up the lookup table that maps PyArray_* macros to the correct APIs.
  // AllocateTensors() below can call Python DecodeState objects, which use
  // them.
  ImportNumpy();

  // `model_data` is used as a raw pointer beyond the scope of this
  // constructor, so we need to increment the reference count so that Python
  // doesn't destroy it during the lifetime of this interpreter.
  Py_INCREF(model_data);

  // Get the input array contained in `model_data` as a byte array
  char* buf = nullptr;
  Py_ssize_t length;
  if (ConvertFromPyString(model_data, &buf, &length) == -1 || buf == nullptr) {
    ThrowValueError(
        "TFLM cannot convert model data from Python object to char *");
  }

  const Model* model = GetModel(buf);
  model_ = model_data;

  // Check if the model has compression metadata but compression is not
  // supported
  if (!IsCompressionSupported() && HasCompressionMetadata(*model)) {
    ThrowRuntimeError(
        "Model contains compressed tensors but the interpreter was not "
        "built with compression support. Please build the Python wheel with "
        "--//:with_compression=true to enable compression support.");
  }

  for (const std::string& registerer : registerers_by_name) {
    if (!AddCustomOpRegistererByName(registerer.c_str(),
                                     &python_ops_resolver_)) {
      ThrowRuntimeError(
          ("TFLM could not register custom op via " + registerer).c_str());
    }
  }

  switch (config) {
    case InterpreterConfig::kAllocationRecording: {
      recording_allocator_ =
          RecordingMicroAllocator::Create(memory_arena_.get(), arena_size);
      allocator_ = recording_allocator_;
      break;
    }
    case InterpreterConfig::kPreserveAllTensors: {
      allocator_ = MicroAllocator::Create(memory_arena_.get(), arena_size,
                                          MemoryPlannerType::kLinear);
      break;
    }
  }
  MicroResourceVariables* resource_variables_ = nullptr;
  if (num_resource_variables > 0)
    resource_variables_ =
        MicroResourceVariables::Create(allocator_, num_resource_variables);

  interpreter_ = new MicroInterpreter(model, python_ops_resolver_, allocator_,
                                      resource_variables_);

  if (alt_decompression_memory_size > 0) {
    TfLiteStatus status =
        interpreter_->SetDecompressionMemory(&alt_decompression_region_, 1);
    if (status != kTfLiteOk) {
      ThrowRuntimeError("TFLM failed to set decompression memory");
    }
  }

  if (decode_custom_registrations != nullptr &&
      PyDict_Size(decode_custom_registrations) > 0) {
    decode_registrations_ = std::make_unique<PythonDecodeRegistrations>(
        decode_custom_registrations);
    TfLiteStatus status = interpreter_->SetCustomDecodeRegistrations(
        decode_registrations_->data(), decode_registrations_->size());
    if (status != kTfLiteOk) {
      ThrowRuntimeError("TFLM failed to set custom decode registrations");
    }
  }

  TfLiteStatus status = interpreter_->AllocateTensors();
  if (status != kTfLiteOk) {
    ThrowPendingOrRuntimeError("TFLM failed to allocate tensors");
  }
}

void InterpreterWrapper::PrintAllocations() {
  if (!recording_allocator_) {
    ThrowValueError("Cannot print allocations as they were not recorded");
    return;
  }
  return recording_allocator_->PrintAllocations();
}

int InterpreterWrapper::Invoke() {
  TfLiteStatus status = interpreter_->Invoke();
  if (status == kTfLiteError) {
    ThrowPendingOrRuntimeError("Interpreter invocation failed.");
  }
  return status;
}

int InterpreterWrapper::Reset() { return interpreter_->Reset(); }

// 1. Check that tensor and input array are safe to access
// 2. Verify that input array metadata matches tensor metadata
// 3. Copy input buffer into target input tensor
void InterpreterWrapper::SetInputTensor(PyObject* data, size_t index) {
  std::unique_ptr<PyObject, PyDecrefDeleter> array_safe(PyArray_FromAny(
      /*op=*/data,
      /*dtype=*/nullptr,
      /*min_depth=*/0,
      /*max_depth=*/0,
      /*requirements=*/NPY_ARRAY_CARRAY,
      /*context=*/nullptr));
  if (!array_safe) {
    ThrowValueError("TFLM cannot convert input to PyArray");
  }

  PyArrayObject* array = reinterpret_cast<PyArrayObject*>(array_safe.get());

  TfLiteTensor* tensor = interpreter_->input(index);
  if (!CheckTensor(tensor)) {
    throw pybind11::error_already_set();
  }

  if (TfLiteTypeFromPyArray(array) != tensor->type) {
    std::string err_str =
        "Cannot set tensor: Got value of type " +
        std::string(TfLiteTypeGetName(TfLiteTypeFromPyArray(array))) +
        " but expected type " + TfLiteTypeGetName(tensor->type) +
        " for input " + std::to_string(index);
    ThrowValueError(err_str.c_str());
  }

  if (PyArray_NDIM(array) != tensor->dims->size) {
    std::string err_str = "Cannot set tensor: Dimension mismatch. Got " +
                          std::to_string(PyArray_NDIM(array)) +
                          " but expected " +
                          std::to_string(tensor->dims->size) + " for input " +
                          std::to_string(index);
    ThrowValueError(err_str.c_str());
  }

  for (int j = 0; j < PyArray_NDIM(array); j++) {
    if (tensor->dims->data[j] != PyArray_SHAPE(array)[j]) {
      std::string err_str =
          "Cannot set tensor: Dimension mismatch. Got " +
          std::to_string(PyArray_SHAPE(array)[j]) + " but expected " +
          std::to_string(tensor->dims->data[j]) + " for dimension " +
          std::to_string(j) + " of input " + std::to_string(index);
      ThrowValueError(err_str.c_str());
    }
  }

  if (tensor->data.data == nullptr && tensor->bytes) {
    ThrowValueError("Cannot set tensor: Tensor is non-empty but has nullptr.");
  }

  size_t size = PyArray_NBYTES(array);
  if (size != tensor->bytes) {
    std::string err_str = "numpy array had " + std::to_string(size) +
                          " bytes but expected " +
                          std::to_string(tensor->bytes) + " bytes.";
    ThrowValueError(err_str.c_str());
  }

  memcpy(tensor->data.data, PyArray_DATA(array), size);
}

// 1. Check that output tensor is supported and safe to access
// 2. Allocate a buffer and copy output tensor data into it
// 3. Set PyArray metadata and transfer ownership to caller
PyObject* InterpreterWrapper::GetOutputTensor(size_t index) const {
  const TfLiteTensor* tensor = interpreter_->output(index);
  if (!CheckTensor(tensor)) {
    return nullptr;
  }
  // Allocate a new buffer with output data to be returned to Python. New memory
  // is allocated here to prevent hard to debug issues in Python, like data
  // potentially changing under the hood, which imposes an implicit requirement
  // that the user needs to be aware of.
  void* data = malloc(tensor->bytes);
  memcpy(data, tensor->data.data, tensor->bytes);

  PyObject* np_array;
  std::vector<npy_intp> dims(tensor->dims->data,
                             tensor->dims->data + tensor->dims->size);
  int py_type_num = TfLiteTypeToPyArrayType(tensor->type);
  np_array =
      PyArray_SimpleNewFromData(dims.size(), dims.data(), py_type_num, data);

  // Transfer ownership to Python so that there's Python will take care of
  // releasing this buffer
  PyArray_ENABLEFLAGS(reinterpret_cast<PyArrayObject*>(np_array),
                      NPY_ARRAY_OWNDATA);

  return PyArray_Return(reinterpret_cast<PyArrayObject*>(np_array));
}

PyObject* InterpreterWrapper::GetTensor(size_t tensor_index,
                                        size_t subgraph_index) {
  if (!interpreter_->preserve_all_tensors()) {
    ThrowRuntimeError(
        "TFLM only supports GetTensor() when using a python interpreter with "
        "the InterpreterConfig.kPeserverAllTensors interpreter_config");
    return nullptr;
  }
  return GetEvalTensorDetails(
      interpreter_->GetTensor(tensor_index, subgraph_index));
}

PyObject* InterpreterWrapper::GetInputTensorDetails(size_t index) const {
  return GetTensorDetails(interpreter_->input(index));
}

PyObject* InterpreterWrapper::GetOutputTensorDetails(size_t index) const {
  return GetTensorDetails(interpreter_->output(index));
}

}  // namespace tflite
