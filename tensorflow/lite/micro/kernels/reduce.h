/* Copyright 2025 The TensorFlow Authors. All Rights Reserved.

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

#ifndef TENSORFLOW_LITE_MICRO_KERNELS_REDUCE_H_
#define TENSORFLOW_LITE_MICRO_KERNELS_REDUCE_H_

#include <cstdint>

#include "tensorflow/lite/micro/builtin_op_data.h"
#include "tensorflow/lite/micro/kernels/internal/types.h"
#include "tensorflow/lite/micro/micro_common.h"

namespace tflite {
namespace micro {

inline constexpr int kReduceInputTensor = 0;
inline constexpr int kReduceAxisTensor = 1;
inline constexpr int kReduceOutputTensor = 0;

struct OpDataReduce {
  int32_t multiplier;
  int shift;
  int scratch_accumulator_idx;
  int scratch_resolved_axis_idx;
  int scratch_input_iter_idx;
  int input_zp;
  float input_scale;
  int output_zp;
  float output_scale;
  int num_output_elements;
  int num_axis;
};

TfLiteStatus PrepareMinMaxHelper(TfLiteContext* context, TfLiteNode* node,
                                 OpDataReduce* op_data);

TfLiteStatus PrepareMeanOrSumHelper(TfLiteContext* context, TfLiteNode* node,
                                    OpDataReduce* op_data);

TfLiteStatus PrepareAllHelper(TfLiteContext* context, TfLiteNode* node,
                              OpDataReduce* op_data);

TfLiteStatus EvalMaxHelper(TfLiteContext* context, TfLiteNode* node,
                           OpDataReduce* op_data);
TfLiteStatus EvalMinHelper(TfLiteContext* context, TfLiteNode* node,
                           OpDataReduce* op_data);
TfLiteStatus EvalMeanHelper(TfLiteContext* context, TfLiteNode* node,
                            OpDataReduce* op_data);
template <typename T>
TfLiteStatus MeanEvalReference(TfLiteContext* context, TfLiteNode* node,
                               const OpDataReduce& op_data);
TfLiteStatus EvalSumHelper(TfLiteContext* context, TfLiteNode* node,
                           OpDataReduce* op_data);
TfLiteStatus EvalAllHelper(TfLiteContext* context, TfLiteNode* node,
                           OpDataReduce* op_data);

TFLMRegistration Register_MEAN();
#if defined(XTENSA)
// Returns a TFLMRegistration struct for MEAN kernel variant that only supports
// float32 input/output.
TFLMRegistration Register_MEAN_FLOAT32();

// Returns a TFLMRegistration struct for MEAN kernel variant that only supports
// int8 input/output.
TFLMRegistration Register_MEAN_INT8();

// Returns a TFLMRegistration struct for MEAN kernel variant that only supports
// int16 input/output.
TFLMRegistration Register_MEAN_INT16();
#else
inline TFLMRegistration Register_MEAN_FLOAT32() { return Register_MEAN(); }

inline TFLMRegistration Register_MEAN_INT8() { return Register_MEAN(); }

inline TFLMRegistration Register_MEAN_INT16() { return Register_MEAN(); }
#endif  // defined(XTENSA)
TFLMRegistration Register_REDUCE_MAX();
TFLMRegistration Register_REDUCE_MIN();
TFLMRegistration Register_SUM();
TFLMRegistration Register_REDUCE_ALL();

}  // namespace micro
using micro::kReduceAxisTensor;
using micro::kReduceInputTensor;
using micro::kReduceOutputTensor;
using micro::OpDataReduce;
using micro::Register_MEAN;
using micro::Register_MEAN_FLOAT32;
using micro::Register_MEAN_INT16;
using micro::Register_MEAN_INT8;
using micro::Register_REDUCE_ALL;
using micro::Register_REDUCE_MAX;
using micro::Register_REDUCE_MIN;
using micro::Register_SUM;
}  // namespace tflite

#endif  // TENSORFLOW_LITE_MICRO_KERNELS_REDUCE_H_
