/* Copyright 2024 The TensorFlow Authors. All Rights Reserved.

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

#include "tensorflow/lite/micro/micro_interpreter.h"

#include <cstdint>
#include <initializer_list>
#include <type_traits>

#include "tensorflow/lite/micro/arena_allocator/recording_single_arena_buffer_allocator.h"
#include "tensorflow/lite/micro/compatibility.h"
#include "tensorflow/lite/micro/micro_arena_constants.h"
#include "tensorflow/lite/micro/micro_profiler_interface.h"
#include "tensorflow/lite/micro/recording_micro_allocator.h"
#include "tensorflow/lite/micro/test_helpers.h"
#include "tensorflow/lite/micro/testing/micro_test_v2.h"

namespace tflite {
namespace {

constexpr size_t buffer_arena_size = 256 * 1024;
alignas(tflite::MicroArenaBufferAlignment()) uint8_t
    arena_buffer[buffer_arena_size];
class MockProfiler : public MicroProfilerInterface {
 public:
  MockProfiler() : event_starts_(0), event_ends_(0) {}

  uint32_t BeginEvent(const char* tag) override {
    event_starts_++;
    return 0;
  }

  void EndEvent(uint32_t event_handle) override { event_ends_++; }

  int event_starts() { return event_starts_; }
  int event_ends() { return event_ends_; }

 private:
  int event_starts_;
  int event_ends_;

  TF_LITE_REMOVE_VIRTUAL_DELETE
};

}  // namespace
}  // namespace tflite

TEST(MicroInterpreterTest, ReuseReportedArenaSize) {
  const tflite::Model* model = tflite::testing::GetSimpleMockModel();
  tflite::testing::TestingOpResolver resolver;
  ASSERT_EQ(kTfLiteOk, tflite::testing::GetTestingOpResolver(resolver));
  alignas(tflite::MicroArenaBufferAlignment()) uint8_t arena[2048];
  size_t required;
  {
    tflite::MicroInterpreter interpreter(model, resolver, arena, sizeof(arena));
    ASSERT_EQ(kTfLiteOk, interpreter.AllocateTensors());
    interpreter.input(0)->data.i32[0] = 21;
    ASSERT_EQ(kTfLiteOk, interpreter.Invoke());
    required = interpreter.arena_required_bytes();
    EXPECT_EQ(0u, required % tflite::MicroArenaBufferAlignment());
    EXPECT_LT(required, sizeof(arena));
    EXPECT_EQ(interpreter.arena_used_bytes(),
              interpreter.arena_persistent_used_bytes() +
                  interpreter.arena_non_persistent_used_bytes());
    EXPECT_GE(required, interpreter.arena_used_bytes());
    EXPECT_GT(interpreter.arena_peak_non_persistent_used_bytes(),
              interpreter.arena_non_persistent_used_bytes());
  }

  tflite::MicroInterpreter exact(model, resolver, arena, required);
  ASSERT_EQ(kTfLiteOk, exact.AllocateTensors());
  exact.input(0)->data.i32[0] = 21;
  ASSERT_EQ(kTfLiteOk, exact.Invoke());
  EXPECT_EQ(42, exact.output(0)->data.i32[0]);
  EXPECT_EQ(required, exact.arena_required_bytes());
}

TEST(MicroInterpreterTest, TestInterpreter) {
  const tflite::Model* model = tflite::testing::GetSimpleMockModel();
  EXPECT_NE(nullptr, model);
  tflite::testing::TestingOpResolver op_resolver;
  EXPECT_EQ(kTfLiteOk, tflite::testing::GetTestingOpResolver(op_resolver));

  constexpr size_t allocator_buffer_size = 2000;
  uint8_t allocator_buffer[allocator_buffer_size];

  // Create a new scope so that we can test the destructor.
  {
    tflite::MicroInterpreter interpreter(model, op_resolver, allocator_buffer,
                                         allocator_buffer_size);
    EXPECT_EQ(interpreter.AllocateTensors(), kTfLiteOk);
    EXPECT_LE(interpreter.arena_used_bytes(), 928u + 100u);
    EXPECT_EQ(static_cast<size_t>(1), interpreter.inputs_size());
    EXPECT_EQ(static_cast<size_t>(2), interpreter.outputs_size());

    TfLiteTensor* input = interpreter.input(0);
    EXPECT_NE(nullptr, input);
    EXPECT_EQ(kTfLiteInt32, input->type);
    EXPECT_EQ(1, input->dims->size);
    EXPECT_EQ(1, input->dims->data[0]);
    EXPECT_EQ(static_cast<size_t>(4), input->bytes);
    EXPECT_NE(nullptr, input->data.i32);
    input->data.i32[0] = 21;

    EXPECT_EQ(kTfLiteOk, interpreter.Invoke());

    TfLiteTensor* output = interpreter.output(0);
    EXPECT_NE(nullptr, output);
    EXPECT_EQ(kTfLiteInt32, output->type);
    EXPECT_EQ(1, output->dims->size);
    EXPECT_EQ(1, output->dims->data[0]);
    EXPECT_EQ(static_cast<size_t>(4), output->bytes);
    EXPECT_NE(nullptr, output->data.i32);
    EXPECT_EQ(42, output->data.i32[0]);

    output = interpreter.output(1);
    EXPECT_NE(nullptr, output);
    EXPECT_EQ(kTfLiteInt32, output->type);
    EXPECT_EQ(1, output->dims->size);
    EXPECT_EQ(1, output->dims->data[0]);
    EXPECT_EQ(static_cast<size_t>(4), output->bytes);
    EXPECT_NE(nullptr, output->data.i32);
    EXPECT_EQ(42, output->data.i32[0]);
  }

  EXPECT_EQ(tflite::testing::MockCustom::freed_, true);
}

#ifdef USE_TFLM_COMPRESSION

TEST(MicroInterpreterTest, TestInterpreterCompression) {
  const tflite::Model* model = tflite::testing::GetSimpleMockModelCompressed();
  EXPECT_NE(nullptr, model);
  tflite::testing::TestingOpResolver op_resolver;
  EXPECT_EQ(kTfLiteOk, tflite::testing::GetTestingOpResolver(op_resolver));

  constexpr size_t kAllocatorBufferSize = 2000;
  uint8_t allocator_buffer[kAllocatorBufferSize];

  // Create a new scope so that we can test the destructor.
  {
    tflite::MicroInterpreter interpreter(model, op_resolver, allocator_buffer,
                                         kAllocatorBufferSize);
    EXPECT_EQ(interpreter.AllocateTensors(), kTfLiteOk);
    EXPECT_EQ(static_cast<size_t>(1), interpreter.inputs_size());
    EXPECT_EQ(static_cast<size_t>(1), interpreter.outputs_size());

    TfLiteTensor* input = interpreter.input(0);
    EXPECT_NE(nullptr, input);
    EXPECT_EQ(kTfLiteInt16, input->type);
    EXPECT_EQ(1, input->dims->size);
    EXPECT_EQ(1, input->dims->data[0]);
    EXPECT_EQ(static_cast<size_t>(2), input->bytes);
    EXPECT_NE(nullptr, input->data.data);
    static_cast<int16_t*>(input->data.data)[0] = 42;

    EXPECT_EQ(kTfLiteOk, interpreter.Invoke());

    const std::initializer_list<int16_t> kGolden = {
        43, 44, 45, 46, 47, 41, 40, 39, 38, 37, 43, 44, 45, 46, 47};
    const int kGoldenCount = kGolden.size();
    TfLiteTensor* output = interpreter.output(0);
    EXPECT_NE(nullptr, output);
    EXPECT_EQ(kTfLiteInt16, output->type);
    EXPECT_EQ(1, output->dims->size);
    EXPECT_EQ(kGoldenCount, output->dims->data[0]);
    EXPECT_EQ(static_cast<size_t>(kGoldenCount * sizeof(*kGolden.begin())),
              output->bytes);
    EXPECT_NE(nullptr, output->data.data);
    for (int i = 0; i < kGoldenCount; i++) {
      EXPECT_EQ(static_cast<int16_t*>(output->data.data)[i],
                kGolden.begin()[i]);
    }
  }
}

TEST(MicroInterpreterTest, TestInterpreterCompressionAltMemoryAfterInit) {
  const tflite::Model* model = tflite::testing::GetSimpleMockModelCompressed();
  EXPECT_NE(nullptr, model);
  tflite::testing::TestingOpResolver op_resolver;
  EXPECT_EQ(kTfLiteOk, tflite::testing::GetTestingOpResolver(op_resolver));

  constexpr size_t kAllocatorBufferSize = 2000;
  uint8_t allocator_buffer[kAllocatorBufferSize];
  constexpr size_t kAltMemSize = 10;
  int16_t alt_mem_1[kAltMemSize];
  int16_t alt_mem_2[kAltMemSize];
  std::initializer_list<tflite::MicroContext::AlternateMemoryRegion> alt_mem = {
      {alt_mem_1, sizeof(alt_mem_1)},
      {alt_mem_2, sizeof(alt_mem_2)},
  };

  // Create a new scope so that we can test the destructor.
  {
    tflite::MicroInterpreter interpreter(model, op_resolver, allocator_buffer,
                                         kAllocatorBufferSize);
    EXPECT_EQ(interpreter.AllocateTensors(), kTfLiteOk);
    EXPECT_EQ(
        interpreter.SetDecompressionMemory(alt_mem.begin(), alt_mem.size()),
        kTfLiteError);
  }
}

TEST(MicroInterpreterTest, TestInterpreterCompressionAltMemoryTooSmall) {
  const tflite::Model* model = tflite::testing::GetSimpleMockModelCompressed();
  EXPECT_NE(nullptr, model);
  tflite::testing::TestingOpResolver op_resolver;
  EXPECT_EQ(kTfLiteOk, tflite::testing::GetTestingOpResolver(op_resolver));

  constexpr size_t kAllocatorBufferSize = 2000;
  uint8_t allocator_buffer[kAllocatorBufferSize];
  constexpr size_t kAltMemSize = 10;
  alignas(16) int16_t alt_mem_1[kAltMemSize] = {};
  alignas(16) int16_t alt_mem_2[kAltMemSize] = {};
  std::initializer_list<tflite::MicroContext::AlternateMemoryRegion> alt_mem = {
      {alt_mem_1, sizeof(alt_mem_1)},
      {alt_mem_2, sizeof(alt_mem_2)},
  };

  // Create a new scope so that we can test the destructor.
  {
    tflite::MicroInterpreter interpreter(model, op_resolver, allocator_buffer,
                                         kAllocatorBufferSize);
    EXPECT_EQ(
        interpreter.SetDecompressionMemory(alt_mem.begin(), alt_mem.size()),
        kTfLiteOk);
    EXPECT_EQ(interpreter.AllocateTensors(), kTfLiteOk);
    EXPECT_EQ(static_cast<size_t>(1), interpreter.inputs_size());
    EXPECT_EQ(static_cast<size_t>(1), interpreter.outputs_size());

    TfLiteTensor* input = interpreter.input(0);
    EXPECT_NE(nullptr, input);
    EXPECT_EQ(kTfLiteInt16, input->type);
    EXPECT_EQ(1, input->dims->size);
    EXPECT_EQ(1, input->dims->data[0]);
    EXPECT_EQ(static_cast<size_t>(2), input->bytes);
    EXPECT_NE(nullptr, input->data.data);
    static_cast<int16_t*>(input->data.data)[0] = 42;

    EXPECT_EQ(kTfLiteOk, interpreter.Invoke());

    const std::initializer_list<int16_t> kGolden = {
        43, 44, 45, 46, 47, 41, 40, 39, 38, 37, 43, 44, 45, 46, 47};
    const int kGoldenCount = kGolden.size();
    TfLiteTensor* output = interpreter.output(0);
    EXPECT_NE(nullptr, output);
    EXPECT_EQ(kTfLiteInt16, output->type);
    EXPECT_EQ(1, output->dims->size);
    EXPECT_EQ(kGoldenCount, output->dims->data[0]);
    EXPECT_EQ(static_cast<size_t>(kGoldenCount * sizeof(*kGolden.begin())),
              output->bytes);
    EXPECT_NE(nullptr, output->data.data);
    for (int i = 0; i < kGoldenCount; i++) {
      EXPECT_EQ(static_cast<int16_t*>(output->data.data)[i],
                kGolden.begin()[i]);
    }
    for (size_t i = 0; i < kAltMemSize; i++) {
      EXPECT_EQ(alt_mem_1[i], 0);
      EXPECT_EQ(alt_mem_2[i], 0);
    }
  }
}

TEST(MicroInterpreterTest, TestInterpreterCompressionAltMemory) {
  const tflite::Model* model = tflite::testing::GetSimpleMockModelCompressed();
  EXPECT_NE(nullptr, model);
  tflite::testing::TestingOpResolver op_resolver;
  EXPECT_EQ(kTfLiteOk, tflite::testing::GetTestingOpResolver(op_resolver));

  constexpr size_t kAllocatorBufferSize = 2000;
  uint8_t allocator_buffer[kAllocatorBufferSize];
  constexpr size_t kAltMemSize = 10;
  alignas(16) int16_t alt_mem_1[kAltMemSize] = {};
  alignas(16) int16_t alt_mem_2[kAltMemSize * 2] = {};
  std::initializer_list<tflite::MicroContext::AlternateMemoryRegion> alt_mem = {
      {alt_mem_1, sizeof(alt_mem_1)},
      {alt_mem_2, sizeof(alt_mem_2)},
  };

  // Create a new scope so that we can test the destructor.
  {
    tflite::MicroInterpreter interpreter(model, op_resolver, allocator_buffer,
                                         kAllocatorBufferSize);
    EXPECT_EQ(
        interpreter.SetDecompressionMemory(alt_mem.begin(), alt_mem.size()),
        kTfLiteOk);
    EXPECT_EQ(interpreter.AllocateTensors(), kTfLiteOk);
    EXPECT_EQ(static_cast<size_t>(1), interpreter.inputs_size());
    EXPECT_EQ(static_cast<size_t>(1), interpreter.outputs_size());

    TfLiteTensor* input = interpreter.input(0);
    EXPECT_NE(nullptr, input);
    EXPECT_EQ(kTfLiteInt16, input->type);
    EXPECT_EQ(1, input->dims->size);
    EXPECT_EQ(1, input->dims->data[0]);
    EXPECT_EQ(static_cast<size_t>(2), input->bytes);
    EXPECT_NE(nullptr, input->data.data);
    static_cast<int16_t*>(input->data.data)[0] = 42;

    EXPECT_EQ(kTfLiteOk, interpreter.Invoke());

    const std::initializer_list<int16_t> kGolden = {
        43, 44, 45, 46, 47, 41, 40, 39, 38, 37, 43, 44, 45, 46, 47};
    const int kGoldenCount = kGolden.size();
    TfLiteTensor* output = interpreter.output(0);
    EXPECT_NE(nullptr, output);
    EXPECT_EQ(kTfLiteInt16, output->type);
    EXPECT_EQ(1, output->dims->size);
    EXPECT_EQ(kGoldenCount, output->dims->data[0]);
    EXPECT_EQ(static_cast<size_t>(kGoldenCount * sizeof(*kGolden.begin())),
              output->bytes);
    EXPECT_NE(nullptr, output->data.data);
    for (int i = 0; i < kGoldenCount; i++) {
      EXPECT_EQ(static_cast<int16_t*>(output->data.data)[i],
                kGolden.begin()[i]);
    }
    std::initializer_list<int16_t> uncompressed = {1,  2,  3, 4, 5, -1, -2, -3,
                                                   -4, -5, 1, 2, 3, 4,  5};
    for (size_t i = 0; i < kAltMemSize; i++) {
      EXPECT_EQ(alt_mem_1[i], 0);
    }
    for (size_t i = 0; i < uncompressed.size(); i++) {
      EXPECT_EQ(alt_mem_2[i], uncompressed.begin()[i]);
    }
    for (size_t i = uncompressed.size();
         i < std::extent<decltype(alt_mem_2)>::value; i++) {
      EXPECT_EQ(alt_mem_2[i], 0);
    }
  }
}

#endif  // USE_TFLM_COMPRESSION

TEST(MicroInterpreterTest, TestMultiTenantInterpreter) {
  tflite::testing::TestingOpResolver op_resolver;
  EXPECT_EQ(kTfLiteOk, tflite::testing::GetTestingOpResolver(op_resolver));
  constexpr size_t arena_size = 8192;
  uint8_t arena[arena_size];

  size_t simple_model_head_usage = 0, complex_model_head_usage = 0;

  // Get simple_model_head_usage.
  {
    tflite::RecordingMicroAllocator* allocator =
        tflite::RecordingMicroAllocator::Create(arena, arena_size);
    const tflite::Model* model0 = tflite::testing::GetSimpleMockModel();
    tflite::MicroInterpreter interpreter0(model0, op_resolver, allocator);
    EXPECT_EQ(kTfLiteOk, interpreter0.AllocateTensors());
    simple_model_head_usage =
        allocator->GetSimpleMemoryAllocator()->GetNonPersistentUsedBytes();

    TfLiteTensor* input = interpreter0.input(0);
    TfLiteTensor* output = interpreter0.output(0);
    input->data.i32[0] = 21;
    EXPECT_EQ(kTfLiteOk, interpreter0.Invoke());
    EXPECT_EQ(42, output->data.i32[0]);
  }

  // Shared allocator for various models.
  tflite::RecordingMicroAllocator* allocator =
      tflite::RecordingMicroAllocator::Create(arena, arena_size);

  // Get complex_model_head_usage. No head space reuse since it's the first
  // model allocated in the `allocator`.
  const tflite::Model* model1 = tflite::testing::GetComplexMockModel();
  tflite::MicroInterpreter interpreter1(model1, op_resolver, allocator);
  EXPECT_EQ(kTfLiteOk, interpreter1.AllocateTensors());
  TfLiteTensor* input1 = interpreter1.input(0);
  TfLiteTensor* output1 = interpreter1.output(0);
  complex_model_head_usage =
      allocator->GetSimpleMemoryAllocator()->GetNonPersistentUsedBytes();

  // Allocate simple model from the same `allocator`. Some head space will
  // be reused thanks to multi-tenant TFLM support. Also makes sure that
  // the output is correct.
  const tflite::Model* model2 = tflite::testing::GetSimpleMockModel();
  tflite::MicroInterpreter interpreter2(model2, op_resolver, allocator);
  EXPECT_EQ(kTfLiteOk, interpreter2.AllocateTensors());
  TfLiteTensor* input2 = interpreter2.input(0);
  TfLiteTensor* output2 = interpreter2.output(0);
  // Verify that 1 + 1 < 2.
  size_t multi_tenant_head_usage =
      allocator->GetSimpleMemoryAllocator()->GetNonPersistentUsedBytes();
  EXPECT_LE(multi_tenant_head_usage,
            complex_model_head_usage + simple_model_head_usage);

  // Now we have model1 and model2 sharing the same `allocator`.
  // Let's make sure that they can produce correct results.
  EXPECT_EQ(kTfLiteInt32, input1->type);
  input1->data.i32[0] = 10;
  EXPECT_EQ(kTfLiteOk, interpreter1.Invoke());
  // Output tensor for the first model.
  EXPECT_EQ(kTfLiteInt32, output1->type);
  EXPECT_EQ(10, output1->data.i32[0]);

  EXPECT_EQ(kTfLiteInt32, input2->type);
  input2->data.i32[0] = 21;
  EXPECT_EQ(kTfLiteOk, interpreter2.Invoke());
  // Output for the second model.
  EXPECT_EQ(kTfLiteInt32, output2->type);
  EXPECT_EQ(42, output2->data.i32[0]);

  // Allocate another complex model from the `allocator` will not increase
  // head space usage.
  const tflite::Model* model3 = tflite::testing::GetComplexMockModel();
  tflite::MicroInterpreter interpreter3(model3, op_resolver, allocator);
  EXPECT_EQ(kTfLiteOk, interpreter3.AllocateTensors());
  TfLiteTensor* input3 = interpreter3.input(0);
  TfLiteTensor* output3 = interpreter3.output(0);
  EXPECT_EQ(kTfLiteInt32, input3->type);
  input3->data.i32[0] = 10;
  EXPECT_EQ(kTfLiteOk, interpreter3.Invoke());
  // Output tensor for the third model.
  EXPECT_EQ(kTfLiteInt32, output3->type);
  EXPECT_EQ(10, output3->data.i32[0]);
  // No increase on the head usage as we're reusing the space.
  EXPECT_EQ(multi_tenant_head_usage,
            allocator->GetSimpleMemoryAllocator()->GetNonPersistentUsedBytes());
}

TEST(MicroInterpreterTest, TestKernelMemoryPlanning) {
  const tflite::Model* model = tflite::testing::GetSimpleStatefulModel();
  EXPECT_NE(nullptr, model);

  tflite::testing::TestingOpResolver op_resolver;
  EXPECT_EQ(kTfLiteOk, tflite::testing::GetTestingOpResolver(op_resolver));

  constexpr size_t allocator_buffer_size = 4096 + 1024;
  uint8_t allocator_buffer[allocator_buffer_size];

  tflite::RecordingMicroAllocator* allocator =
      tflite::RecordingMicroAllocator::Create(allocator_buffer,
                                              allocator_buffer_size);

  // Make sure kernel memory planning works in multi-tenant context.
  for (int i = 0; i < 3; i++) {
    tflite::MicroInterpreter interpreter(model, op_resolver, allocator);
    EXPECT_EQ(interpreter.AllocateTensors(), kTfLiteOk);
    EXPECT_EQ(static_cast<size_t>(1), interpreter.inputs_size());
    EXPECT_EQ(static_cast<size_t>(2), interpreter.outputs_size());

    TfLiteTensor* input = interpreter.input(0);
    EXPECT_EQ(1, input->dims->size);
    EXPECT_EQ(3, input->dims->data[0]);
    input->data.uint8[0] = 2;
    input->data.uint8[1] = 3;
    input->data.uint8[2] = 1;

    uint8_t expected_median = 2;

    {
      EXPECT_EQ(kTfLiteOk, interpreter.Invoke());
      TfLiteTensor* median = interpreter.output(0);
      EXPECT_EQ(expected_median, median->data.uint8[0]);
      TfLiteTensor* invoke_count = interpreter.output(1);
      EXPECT_EQ(1, invoke_count->data.i32[0]);
    }

    {
      EXPECT_EQ(kTfLiteOk, interpreter.Invoke());
      TfLiteTensor* median = interpreter.output(0);
      EXPECT_EQ(expected_median, median->data.uint8[0]);
      TfLiteTensor* invoke_count = interpreter.output(1);
      EXPECT_EQ(2, invoke_count->data.i32[0]);
    }
  }
}

// The interpreter initialization requires multiple steps and this test case
// ensures that simply creating and destructing an interpreter object is ok.
// b/147830765 has one example of a change that caused trouble for this simple
// case.
TEST(MicroInterpreterTest, TestIncompleteInitialization) {
  const tflite::Model* model = tflite::testing::GetComplexMockModel();
  EXPECT_NE(nullptr, model);

  tflite::testing::TestingOpResolver op_resolver;
  EXPECT_EQ(kTfLiteOk, tflite::testing::GetTestingOpResolver(op_resolver));

  constexpr size_t allocator_buffer_size = 2048;
  uint8_t allocator_buffer[allocator_buffer_size];

  tflite::MicroInterpreter interpreter(model, op_resolver, allocator_buffer,
                                       allocator_buffer_size);
}

// Test that an interpreter with a supplied profiler correctly calls the
// profiler each time an operator is invoked.
TEST(MicroInterpreterTest, InterpreterWithProfilerShouldProfileOps) {
  const tflite::Model* model = tflite::testing::GetComplexMockModel();
  EXPECT_NE(nullptr, model);

  tflite::testing::TestingOpResolver op_resolver;
  EXPECT_EQ(kTfLiteOk, tflite::testing::GetTestingOpResolver(op_resolver));

  constexpr size_t allocator_buffer_size = 2048;
  uint8_t allocator_buffer[allocator_buffer_size];
  tflite::MockProfiler profiler;
  tflite::MicroInterpreter interpreter(model, op_resolver, allocator_buffer,
                                       allocator_buffer_size, nullptr,
                                       &profiler);

  EXPECT_EQ(profiler.event_starts(), 0);
  EXPECT_EQ(profiler.event_ends(), 0);
  EXPECT_EQ(interpreter.AllocateTensors(), kTfLiteOk);
  EXPECT_EQ(interpreter.Invoke(), kTfLiteOk);
#ifndef TF_LITE_STRIP_ERROR_STRINGS
  EXPECT_EQ(profiler.event_starts(), 3);
  EXPECT_EQ(profiler.event_ends(), 3);
#else
  EXPECT_EQ(profiler.event_starts(), 0);
  EXPECT_EQ(profiler.event_ends(), 0);
#endif
}

TEST(MicroInterpreterTest,
     TestIncompleteInitializationAllocationsWithSmallArena) {
  const tflite::Model* model = tflite::testing::GetComplexMockModel();
  EXPECT_NE(nullptr, model);

  tflite::testing::TestingOpResolver op_resolver;
  EXPECT_EQ(kTfLiteOk, tflite::testing::GetTestingOpResolver(op_resolver));

  // This test is designed to create the following classes/buffers successfully
  // on the arena:
  //
  // From tail: RecordingSingleArenaBufferAllocator, RecordingMicroAllocator,
  //        RecordingMicroAllocator.
  //
  // From head:ScratchBufferRequest buffer.
  //
  // Since sizes of the above classes vary between architecture, we use sizeof
  // for whatever is visible from this test file. For those that are not visible
  // from this test file, we use the upper bound for x86 architecture since it
  // is not ideal to expose definitions for test only.
  constexpr size_t max_scratch_buffer_request_size = 192;
  constexpr size_t max_micro_builtin_data_allocator_size = 16;
  constexpr size_t allocator_buffer_size =
      sizeof(tflite::RecordingSingleArenaBufferAllocator) +
      sizeof(tflite::RecordingMicroAllocator) +
      max_micro_builtin_data_allocator_size + max_scratch_buffer_request_size;
  uint8_t allocator_buffer[allocator_buffer_size];

  tflite::RecordingMicroAllocator* allocator =
      tflite::RecordingMicroAllocator::Create(allocator_buffer,
                                              allocator_buffer_size);
  EXPECT_NE(nullptr, allocator);

  tflite::MicroInterpreter interpreter(model, op_resolver, allocator);

  // Interpreter fails because arena is too small:
  EXPECT_EQ(interpreter.Invoke(), kTfLiteError);

  // The head buffer use cannot exceed the upper bound from x86.
  EXPECT_LE(allocator->GetSimpleMemoryAllocator()->GetNonPersistentUsedBytes(),
            max_scratch_buffer_request_size);

  // Ensure allocations are zero (ignore tail since some internal structs are
  // initialized with this space):
  EXPECT_EQ(static_cast<size_t>(0),
            allocator
                ->GetRecordedAllocation(
                    tflite::RecordedAllocationType::kTfLiteEvalTensorData)
                .used_bytes);
  EXPECT_EQ(
      static_cast<size_t>(0),
      allocator
          ->GetRecordedAllocation(
              tflite::RecordedAllocationType::kTfLiteTensorVariableBufferData)
          .used_bytes);
  EXPECT_EQ(
      static_cast<size_t>(0),
      allocator->GetRecordedAllocation(tflite::RecordedAllocationType::kOpData)
          .used_bytes);
}

TEST(MicroInterpreterTest, TestInterpreterDoesNotAllocateUntilInvoke) {
  const tflite::Model* model = tflite::testing::GetComplexMockModel();
  EXPECT_NE(nullptr, model);

  tflite::testing::TestingOpResolver op_resolver;
  EXPECT_EQ(kTfLiteOk, tflite::testing::GetTestingOpResolver(op_resolver));

  constexpr size_t allocator_buffer_size = 1024 * 10;
  uint8_t allocator_buffer[allocator_buffer_size];

  tflite::RecordingMicroAllocator* allocator =
      tflite::RecordingMicroAllocator::Create(allocator_buffer,
                                              allocator_buffer_size);
  EXPECT_NE(nullptr, allocator);

  tflite::MicroInterpreter interpreter(model, op_resolver, allocator);

  // Ensure allocations are zero (ignore tail since some internal structs are
  // initialized with this space):
  EXPECT_EQ(static_cast<size_t>(0),
            allocator->GetSimpleMemoryAllocator()->GetNonPersistentUsedBytes());
  EXPECT_EQ(
      static_cast<size_t>(0),
      allocator
          ->GetRecordedAllocation(
              tflite::RecordedAllocationType::kTfLiteTensorVariableBufferData)
          .used_bytes);
  EXPECT_EQ(static_cast<size_t>(0),
            allocator
                ->GetRecordedAllocation(
                    tflite::RecordedAllocationType::kTfLiteEvalTensorData)
                .used_bytes);
  EXPECT_EQ(
      static_cast<size_t>(0),
      allocator->GetRecordedAllocation(tflite::RecordedAllocationType::kOpData)
          .used_bytes);

  EXPECT_EQ(interpreter.Invoke(), kTfLiteOk);
  allocator->PrintAllocations();

  // Allocation sizes vary based on platform - check that allocations are now
  // non-zero:
  EXPECT_GT(allocator->GetSimpleMemoryAllocator()->GetNonPersistentUsedBytes(),
            static_cast<size_t>(0));
  EXPECT_GT(allocator
                ->GetRecordedAllocation(
                    tflite::RecordedAllocationType::kTfLiteEvalTensorData)
                .used_bytes,
            0u);

  EXPECT_GT(
      allocator
          ->GetRecordedAllocation(
              tflite::RecordedAllocationType::kTfLiteTensorVariableBufferData)
          .used_bytes,
      static_cast<size_t>(0));

  // TODO(b/160160549): This check is mostly meaningless right now because the
  // operator creation in our mock models is inconsistent.  Revisit what
  // this check should be once the mock models are properly created.
  EXPECT_EQ(
      allocator->GetRecordedAllocation(tflite::RecordedAllocationType::kOpData)
          .used_bytes,
      static_cast<size_t>(0));
}

TEST(MicroInterpreterTest, TestInterpreterMultipleInputs) {
  const tflite::Model* model = tflite::testing::GetSimpleMultipleInputsModel();
  EXPECT_NE(nullptr, model);

  tflite::testing::TestingOpResolver op_resolver;
  EXPECT_EQ(kTfLiteOk, tflite::testing::GetTestingOpResolver(op_resolver));

  constexpr size_t allocator_buffer_size = 2000;
  uint8_t allocator_buffer[allocator_buffer_size];

  // Create a new scope so that we can test the destructor.
  {
    tflite::MicroInterpreter interpreter(model, op_resolver, allocator_buffer,
                                         allocator_buffer_size);

    EXPECT_EQ(interpreter.AllocateTensors(), kTfLiteOk);
    EXPECT_LE(interpreter.arena_used_bytes(), 928u + 100u);

    EXPECT_EQ(static_cast<size_t>(3), interpreter.inputs_size());
    EXPECT_EQ(static_cast<size_t>(1), interpreter.outputs_size());

    TfLiteTensor* input = interpreter.input(0);
    EXPECT_NE(nullptr, input);
    EXPECT_EQ(kTfLiteInt32, input->type);
    EXPECT_EQ(1, input->dims->size);
    EXPECT_EQ(1, input->dims->data[0]);
    EXPECT_EQ(static_cast<size_t>(4), input->bytes);
    EXPECT_NE(nullptr, input->data.i32);
    input->data.i32[0] = 21;

    TfLiteTensor* input1 = interpreter.input(1);
    EXPECT_NE(nullptr, input1);
    EXPECT_EQ(kTfLiteInt8, input1->type);
    EXPECT_EQ(1, input1->dims->size);
    EXPECT_EQ(1, input1->dims->data[0]);
    EXPECT_EQ(static_cast<size_t>(1), input1->bytes);
    EXPECT_NE(nullptr, input1->data.i32);
    input1->data.i32[0] = 21;

    TfLiteTensor* input2 = interpreter.input(2);
    EXPECT_NE(nullptr, input2);
    EXPECT_EQ(kTfLiteInt32, input2->type);
    EXPECT_EQ(1, input2->dims->size);
    EXPECT_EQ(1, input2->dims->data[0]);
    EXPECT_EQ(static_cast<size_t>(4), input2->bytes);
    EXPECT_NE(nullptr, input2->data.i32);
    input2->data.i32[0] = 24;

    EXPECT_EQ(kTfLiteOk, interpreter.Invoke());

    TfLiteTensor* output = interpreter.output(0);
    EXPECT_NE(nullptr, output);
    EXPECT_EQ(kTfLiteInt32, output->type);
    EXPECT_EQ(1, output->dims->size);
    EXPECT_EQ(1, output->dims->data[0]);
    EXPECT_EQ(static_cast<size_t>(4), output->bytes);
    EXPECT_NE(nullptr, output->data.i32);
    EXPECT_EQ(66, output->data.i32[0]);
  }

  EXPECT_EQ(tflite::testing::MultipleInputs::freed_, true);
}

TEST(MicroInterpreterTest, TestInterpreterNullInputsAndOutputs) {
  const tflite::Model* model =
      tflite::testing::GetSimpleModelWithNullInputsAndOutputs();
  EXPECT_NE(nullptr, model);

  tflite::testing::TestingOpResolver op_resolver;
  EXPECT_EQ(kTfLiteOk, tflite::testing::GetTestingOpResolver(op_resolver));
  EXPECT_EQ(kTfLiteOk, op_resolver.AddCallOnce());

  constexpr size_t allocator_buffer_size = 2000;
  uint8_t allocator_buffer[allocator_buffer_size];

  tflite::MicroInterpreter interpreter(model, op_resolver, allocator_buffer,
                                       allocator_buffer_size);

  EXPECT_EQ(interpreter.AllocateTensors(), kTfLiteOk);

  EXPECT_EQ(static_cast<size_t>(1), interpreter.inputs_size());
  EXPECT_EQ(static_cast<size_t>(1), interpreter.outputs_size());

  EXPECT_EQ(kTfLiteOk, interpreter.Invoke());
}

TEST(MicroInterpreterTest, TestInterpreterWithoutSubgraphInputsOutputs) {
  tflite::testing::TestingOpResolver op_resolver;
  constexpr size_t allocator_buffer_size = 2000;
  uint8_t allocator_buffer[allocator_buffer_size];
  tflite::MicroInterpreter interpreter(
      tflite::testing::GetModelWithoutSubgraphInputsOutputs(), op_resolver,
      allocator_buffer, allocator_buffer_size);

  ASSERT_EQ(kTfLiteOk, interpreter.AllocateTensors());
  EXPECT_EQ(static_cast<size_t>(0), interpreter.inputs_size());
  EXPECT_EQ(static_cast<size_t>(0), interpreter.outputs_size());
  EXPECT_EQ(static_cast<flatbuffers::uoffset_t>(0),
            interpreter.inputs().size());
  EXPECT_EQ(static_cast<flatbuffers::uoffset_t>(0),
            interpreter.outputs().size());
}

// This test is disabled from Bluepill platform because it requires more SRAM
// than what our Bluepill simulation platform specifies.
TEST(MicroInterpreterTest, TestArenaUsedBytes) {
  const tflite::Model* model = tflite::testing::GetModelWith256x256Tensor();
  EXPECT_NE(nullptr, model);

  tflite::testing::TestingOpResolver op_resolver;
  EXPECT_EQ(kTfLiteOk, tflite::testing::GetTestingOpResolver(op_resolver));
  tflite::MicroInterpreter interpreter(model, op_resolver, tflite::arena_buffer,
                                       tflite::buffer_arena_size);
  EXPECT_EQ(interpreter.AllocateTensors(), kTfLiteOk);

  // Store the required arena size before Invoke() because this is what this
  // api might be used.
  size_t used_arena_size = interpreter.arena_used_bytes();

  EXPECT_EQ(interpreter.Invoke(), kTfLiteOk);

  // The reported used_arena_size plus alignment padding is sufficient for this
  // model to run. Plus alignment padding is because SingleArenaBufferAllocator
  // is given the arena after the alignment.
  size_t required_arena_size =
      used_arena_size + tflite::MicroArenaBufferAlignment();
  tflite::MicroInterpreter interpreter2(
      model, op_resolver, tflite::arena_buffer, required_arena_size);
  EXPECT_EQ(interpreter2.AllocateTensors(), kTfLiteOk);

  EXPECT_EQ(interpreter2.Invoke(), kTfLiteOk);
}

TEST(MicroInterpreterTest, TestGetTensorFailsNoLinearMemoryPlanner) {
  const tflite::Model* model = tflite::testing::GetModelWith256x256Tensor();
  EXPECT_NE(model, nullptr);

  tflite::testing::TestingOpResolver op_resolver;
  EXPECT_EQ(tflite::testing::GetTestingOpResolver(op_resolver), kTfLiteOk);
  tflite::MicroInterpreter interpreter(model, op_resolver, tflite::arena_buffer,
                                       tflite::buffer_arena_size);
  EXPECT_EQ(interpreter.AllocateTensors(), kTfLiteOk);

  EXPECT_EQ(interpreter.Invoke(), kTfLiteOk);

  // GetTensor Should return a null_ptr when a linear memory planner isn't used
  // to initialize it. preserve_all_tensors() getter should also return false
  EXPECT_EQ(interpreter.preserve_all_tensors(), false);
  EXPECT_EQ(interpreter.GetTensor(0), nullptr);
}

TEST(MicroInterpreterTest, TestDynamicTensorFails) {
  tflite::testing::TestingOpResolver op_resolver;
  EXPECT_EQ(kTfLiteOk, tflite::testing::GetTestingOpResolver(op_resolver));

  constexpr size_t kAllocatorBufferSize = 2000;
  uint8_t allocator_buffer[kAllocatorBufferSize];

  // Use a new scope for each MicroInterpreter
  {
    // test with 0 in shape
    const tflite::Model* model =
        tflite::testing::GetNoOpModelWithTensorShape({3, 2, 0});
    EXPECT_NE(nullptr, model);
    tflite::MicroInterpreter interpreter(model, op_resolver, allocator_buffer,
                                         kAllocatorBufferSize);
    EXPECT_EQ(interpreter.AllocateTensors(), kTfLiteError);
  }

  // Use a new scope for each MicroInterpreter
  {
    // test with -1 in shape
    const tflite::Model* model =
        tflite::testing::GetNoOpModelWithTensorShape({3, 2, -1});
    EXPECT_NE(nullptr, model);
    tflite::MicroInterpreter interpreter(model, op_resolver, allocator_buffer,
                                         kAllocatorBufferSize);
    EXPECT_EQ(interpreter.AllocateTensors(), kTfLiteError);
  }
}

TF_LITE_MICRO_TESTS_MAIN
