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
#ifndef TENSORFLOW_LITE_MICRO_MICRO_INTERPRETER_H_
#define TENSORFLOW_LITE_MICRO_MICRO_INTERPRETER_H_

#include <cstddef>
#include <cstdint>

#ifdef USE_TFLM_COMPRESSION

#include <initializer_list>

#endif  // USE_TFLM_COMPRESSION

#include "flatbuffers/flatbuffers.h"  // from @flatbuffers
#include "tensorflow/lite/micro/kernels/internal/tensor_ctypes.h"
#include "tensorflow/lite/micro/micro_allocator.h"
#include "tensorflow/lite/micro/micro_common.h"
#include "tensorflow/lite/micro/micro_interpreter_context.h"
#include "tensorflow/lite/micro/micro_interpreter_graph.h"
#include "tensorflow/lite/micro/micro_op_resolver.h"
#include "tensorflow/lite/micro/micro_profiler_interface.h"
#include "tensorflow/lite/micro/portable_type_to_tflitetype.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"  // IWYU pragma: export

/// Copied from tensorflow/lite/version.h to avoid a dependency chain into
// tensorflow/core.
#define TFLITE_SCHEMA_VERSION (3)

namespace tflite {
namespace micro {

class MicroInterpreter {
 public:
  // The lifetime of the model, op resolver, tensor arena, error reporter,
  // resource variables, and profiler must be at least as long as that of the
  // interpreter object, since the interpreter may need to access them at any
  // time. This means that you should usually create them with the same scope as
  // each other, for example having them all allocated on the stack as local
  // variables through a top-level function. The interpreter doesn't do any
  // deallocation of any of the pointed-to objects, ownership remains with the
  // caller.
  MicroInterpreter(const Model* model, const MicroOpResolver& op_resolver,
                   uint8_t* tensor_arena, size_t tensor_arena_size,
                   MicroResourceVariables* resource_variables = nullptr,
                   MicroProfilerInterface* profiler = nullptr,
                   bool preserve_all_tensors = false);

  // Create an interpreter instance using an existing MicroAllocator instance.
  // This constructor should be used when creating an allocator that needs to
  // have allocation handled in more than one interpreter or for recording
  // allocations inside the interpreter. The lifetime of the allocator must be
  // as long as that of the interpreter object.
  MicroInterpreter(const Model* model, const MicroOpResolver& op_resolver,
                   MicroAllocator* allocator,
                   MicroResourceVariables* resource_variables = nullptr,
                   MicroProfilerInterface* profiler = nullptr);

  ~MicroInterpreter();

  // Runs through the model and allocates all necessary input, output and
  // intermediate tensors.
  TfLiteStatus AllocateTensors();

  // In order to support partial graph runs for strided models, this can return
  // values other than kTfLiteOk and kTfLiteError.
  // TODO(b/149795762): Add this to the TfLiteStatus enum.
  TfLiteStatus Invoke();

  // This is the recommended API for an application to pass an external payload
  // pointer as an external context to kernels. The life time of the payload
  // pointer should be at least as long as this interpreter. TFLM supports only
  // one external context.
  TfLiteStatus SetMicroExternalContext(void* external_context_payload);

  TfLiteTensor* input(size_t index);
  size_t inputs_size() const { return inputs().size(); }
  const flatbuffers::Vector<int32_t>& inputs() const;
  TfLiteTensor* input_tensor(size_t index) { return input(index); }
  template <class T>
  T* typed_input_tensor(int tensor_index) {
    if (TfLiteTensor* tensor_ptr = input_tensor(tensor_index)) {
      if (tensor_ptr->type == typeToTfLiteType<T>()) {
        return micro::GetTensorData<T>(tensor_ptr);
      }
    }
    return nullptr;
  }

  TfLiteTensor* output(size_t index);
  size_t outputs_size() const { return outputs().size(); }
  const flatbuffers::Vector<int32_t>& outputs() const;
  TfLiteTensor* output_tensor(size_t index) { return output(index); }
  template <class T>
  T* typed_output_tensor(int tensor_index) {
    if (TfLiteTensor* tensor_ptr = output_tensor(tensor_index)) {
      if (tensor_ptr->type == typeToTfLiteType<T>()) {
        return micro::GetTensorData<T>(tensor_ptr);
      }
    }
    return nullptr;
  }

  // Returns a pointer to the tensor for the corresponding tensor_index
  TfLiteEvalTensor* GetTensor(int tensor_index, int subgraph_index = 0);

  // Zeros out a single variable tensor in a specified subgraph in the model.
  TfLiteStatus ResetVariableTensor(int tensor_index, int subgraph_index = 0);

  // Reset the state to be what you would expect when the interpreter is first
  // created. i.e. after Init and Prepare is called for the very first time.
  TfLiteStatus Reset();

  TfLiteStatus initialization_status() const { return initialization_status_; }

  // Populates node and registration pointers representing the inference graph
  // of the model from values inside the flatbuffer (loaded from the TfLiteModel
  // instance). Persistent data (e.g. operator data) is allocated from the
  // arena.
  TfLiteStatus PrepareNodeAndRegistrationDataFromFlatbuffer();

  // Current usage can fall after temporary allocations are reset.
  size_t arena_used_bytes() const { return allocator_.used_bytes(); }
  size_t arena_persistent_used_bytes() const {
    return allocator_.persistent_used_bytes();
  }
  size_t arena_non_persistent_used_bytes() const {
    return allocator_.non_persistent_used_bytes();
  }
  size_t arena_peak_non_persistent_used_bytes() const {
    return allocator_.peak_non_persistent_used_bytes();
  }

  // Size for an aligned arena based on allocations observed so far. Call
  // after exercising the model, including any optional tensor accessors.
  size_t arena_required_bytes() const { return allocator_.required_bytes(); }

  // Returns True if all Tensors are being preserved
  // TODO(b/297106074) : revisit making C++ example or test for
  // preserve_all_tensors
  bool preserve_all_tensors() const {
    return allocator_.preserves_all_tensor();
  }

  // Set the alternate MicroProfilerInterface.
  // This value is passed through to the MicroContext.
  // This can be used to profile subsystems simultaneously with the profiling
  // of kernels during the Eval phase.  See (b/379584353).
  // The alternate MicroProfilerInterface is currently used by the tensor
  // decompression subsystem.
  TfLiteStatus SetAlternateProfiler(MicroProfilerInterface* alt_profiler);

  // Set the alternate decompression memory regions.
  // Can only be called during the MicroInterpreter kInit state (i.e. must
  // be called before MicroInterpreter::AllocateTensors).
  // The regions pointer argument is the start of a
  // MicroContext::AlternateMemoryRegion array where the length of the array is
  // given by the count argument.
  // The lifetime of the MicroContext::AlternateMemoryRegion array must be at
  // least that of the MicroInterpreter.
  TfLiteStatus SetDecompressionMemory(
      const MicroContext::AlternateMemoryRegion* regions, size_t count);

  // Set the DECODE operator custom registrations.
  // Can only be called during the MicroInterpreter kInit state (i.e. must
  // be called before MicroInterpreter::AllocateTensors).
  // The registrations pointer argument is the start of a
  // MicroContext::CustomDecodeRegistration array where the length of the array
  // is given by the count argument. The lifetime of the
  // MicroContext::CustomDecodeRegistration array must be at least that of the
  // MicroInterpreter.
  TfLiteStatus SetCustomDecodeRegistrations(
      const MicroContext::CustomDecodeRegistration* registrations,
      size_t count);

 protected:
  const MicroAllocator& allocator() const { return allocator_; }
  const TfLiteContext& context() const { return context_; }

 private:
  // TODO(b/158263161): Consider switching to Create() function to enable better
  // error reporting during initialization.
  void Init(MicroProfilerInterface* profiler);

  // Gets the current subgraph index used from within context methods.
  int get_subgraph_index() { return graph_.GetCurrentSubgraphIndex(); }

  const Model* model_;
  const MicroOpResolver& op_resolver_;
  TfLiteContext context_ = {};
  MicroAllocator& allocator_;
  MicroInterpreterGraph graph_;
  bool tensors_allocated_;

  TfLiteStatus initialization_status_;

  ScratchBufferHandle* scratch_buffer_handles_ = nullptr;

  // TODO(b/162311891): Clean these pointers up when this class supports buffers
  // from TfLiteEvalTensor.
  TfLiteTensor** input_tensors_;
  TfLiteTensor** output_tensors_;

  MicroInterpreterContext micro_context_;
};

}  // namespace micro

using micro::MicroInterpreter;

}  // namespace tflite

#endif  // TENSORFLOW_LITE_MICRO_MICRO_INTERPRETER_H_
