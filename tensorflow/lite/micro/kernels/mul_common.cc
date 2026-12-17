/* Copyright 2023 The TensorFlow Authors. All Rights Reserved.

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

#include <cstddef>
#include <cstdint>
#include <new>

#include "tensorflow/lite/micro/compatibility.h"
#include "tensorflow/lite/micro/kernels/internal/quantization_util.h"
#include "tensorflow/lite/micro/kernels/internal/reference/integer_ops/mul.h"
#include "tensorflow/lite/micro/kernels/internal/reference/mul.h"
#include "tensorflow/lite/micro/kernels/internal/reference/process_broadcast_shapes.h"
#include "tensorflow/lite/micro/kernels/internal/tensor_ctypes.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/mul.h"
#include "tensorflow/lite/micro/memory_helpers.h"
#include "tensorflow/lite/micro/micro_common.h"

namespace tflite {
namespace micro {
namespace {

ArithmeticParams MakeQuantizedMulParams(const OpDataMul& data) {
  ArithmeticParams op_params = {};
  op_params.quantized_activation_min = data.output_activation_min;
  op_params.quantized_activation_max = data.output_activation_max;
  op_params.float_activation_max = data.output_activation_max_f32;
  op_params.input1_offset = -data.input1_zero_point;
  op_params.input2_offset = -data.input2_zero_point;
  op_params.output_offset = data.output_zero_point;
  op_params.output_multiplier = data.output_multiplier;
  op_params.output_shift = data.output_shift;
  return op_params;
}

template <typename T>
void EvalMulIntegerReference(const OpDataMul& data,
                             const TfLiteEvalTensor* input1,
                             const TfLiteEvalTensor* input2,
                             TfLiteEvalTensor* output) {
  ArithmeticParams op_params = MakeQuantizedMulParams(data);
  const RuntimeShape input1_shape = tflite::micro::GetTensorShape(input1);
  const RuntimeShape input2_shape = tflite::micro::GetTensorShape(input2);
  const RuntimeShape output_shape = tflite::micro::GetTensorShape(output);
  const T* input1_data = tflite::micro::GetTensorData<T>(input1);
  const T* input2_data = tflite::micro::GetTensorData<T>(input2);
  T* output_data = tflite::micro::GetTensorData<T>(output);

  if (reference_ops::ProcessBroadcastShapes(input1_shape, input2_shape,
                                            &op_params)) {
    reference_integer_ops::BroadcastMul4DSlow(
        op_params, input1_shape, input1_data, input2_shape, input2_data,
        output_shape, output_data);
  } else {
    reference_integer_ops::Mul(op_params, input1_shape, input1_data,
                               input2_shape, input2_data, output_shape,
                               output_data);
  }
}

}  // namespace

const int kMulInput1Tensor = 0;
const int kMulInput2Tensor = 1;
const int kMulOutputTensor = 0;

void* MulInit(TfLiteContext* context, const char* buffer, size_t length) {
  void* data = context->AllocatePersistentBuffer(context, sizeof(OpDataMul));
  if (data == nullptr) {
    return nullptr;
  }
  return new (data) OpDataMul();
}

TfLiteStatus CalculateOpDataMul(TfLiteContext* context, TfLiteNode* node,
                                TfLiteMulParams* params, OpDataMul* data) {
  MicroContext* micro_context = GetMicroContext(context);

  TfLiteTensor* input1 =
      micro_context->AllocateTempInputTensor(node, kMulInput1Tensor);
  TF_LITE_ENSURE(context, input1 != nullptr);
  TfLiteTensor* input2 =
      micro_context->AllocateTempInputTensor(node, kMulInput2Tensor);
  TF_LITE_ENSURE(context, input2 != nullptr);
  TfLiteTensor* output =
      micro_context->AllocateTempOutputTensor(node, kMulOutputTensor);
  TF_LITE_ENSURE(context, output != nullptr);

  TF_LITE_ENSURE_EQ(context, NumInputs(node), 2);
  TF_LITE_ENSURE_EQ(context, NumOutputs(node), 1);

  TF_LITE_ENSURE_TYPES_EQ(context, input1->type, input2->type);

  if (output->type == kTfLiteInt8 || output->type == kTfLiteInt16) {
    TF_LITE_ENSURE_STATUS(CalculateActivationRangeQuantized(
        context, params->activation, output, &data->output_activation_min,
        &data->output_activation_max));

    double real_multiplier = static_cast<double>(input1->params.scale) *
                             static_cast<double>(input2->params.scale) /
                             static_cast<double>(output->params.scale);
    QuantizeMultiplier(real_multiplier, &data->output_multiplier,
                       &data->output_shift);

    data->input1_zero_point = input1->params.zero_point;
    data->input2_zero_point = input2->params.zero_point;
    data->output_zero_point = output->params.zero_point;

    if (input1->type == kTfLiteInt16) {
      TF_LITE_ENSURE_EQ(context, data->input1_zero_point, 0);
      TF_LITE_ENSURE_EQ(context, data->input2_zero_point, 0);
      TF_LITE_ENSURE_EQ(context, data->output_zero_point, 0);
    }
  } else if (output->type == kTfLiteInt32) {
    CalculateActivationRange(params->activation, &data->output_activation_min,
                             &data->output_activation_max);
  } else {
    CalculateActivationRange(params->activation,
                             &data->output_activation_min_f32,
                             &data->output_activation_max_f32);
  }

  micro_context->DeallocateTempTfLiteTensor(input1);
  micro_context->DeallocateTempTfLiteTensor(input2);
  micro_context->DeallocateTempTfLiteTensor(output);
  return kTfLiteOk;
}

TfLiteStatus MulPrepare(TfLiteContext* context, TfLiteNode* node) {
  TFLITE_DCHECK(node->builtin_data != nullptr);
  auto* params = static_cast<TfLiteMulParams*>(node->builtin_data);

  TFLITE_DCHECK(node->user_data != nullptr);
  OpDataMul* data = static_cast<OpDataMul*>(node->user_data);

  return CalculateOpDataMul(context, node, params, data);
}

template <>
void MulEvalReference<float>(const OpDataMul& data,
                             const TfLiteEvalTensor* input1,
                             const TfLiteEvalTensor* input2,
                             TfLiteEvalTensor* output) {
  ArithmeticParams op_params = {};
  op_params.float_activation_min = data.output_activation_min_f32;
  op_params.float_activation_max = data.output_activation_max_f32;

  const RuntimeShape input1_shape = tflite::micro::GetTensorShape(input1);
  const RuntimeShape input2_shape = tflite::micro::GetTensorShape(input2);
  const RuntimeShape output_shape = tflite::micro::GetTensorShape(output);
  const float* input1_data = tflite::micro::GetTensorData<float>(input1);
  const float* input2_data = tflite::micro::GetTensorData<float>(input2);
  float* output_data = tflite::micro::GetTensorData<float>(output);

  if (reference_ops::ProcessBroadcastShapes(input1_shape, input2_shape,
                                            &op_params)) {
    reference_ops::BroadcastMul4DSlow(op_params, input1_shape, input1_data,
                                      input2_shape, input2_data, output_shape,
                                      output_data);
  } else {
    reference_ops::Mul(op_params, input1_shape, input1_data, input2_shape,
                       input2_data, output_shape, output_data);
  }
}

template <>
void MulEvalReference<int8_t>(const OpDataMul& data,
                              const TfLiteEvalTensor* input1,
                              const TfLiteEvalTensor* input2,
                              TfLiteEvalTensor* output) {
  EvalMulIntegerReference<int8_t>(data, input1, input2, output);
}

template <>
void MulEvalReference<int16_t>(const OpDataMul& data,
                               const TfLiteEvalTensor* input1,
                               const TfLiteEvalTensor* input2,
                               TfLiteEvalTensor* output) {
  TFLITE_DCHECK_EQ(-data.input1_zero_point, 0);
  TFLITE_DCHECK_EQ(-data.input2_zero_point, 0);
  TFLITE_DCHECK_EQ(data.output_zero_point, 0);
  EvalMulIntegerReference<int16_t>(data, input1, input2, output);
}

template <>
void MulEvalReference<int32_t>(const OpDataMul& data,
                               const TfLiteEvalTensor* input1,
                               const TfLiteEvalTensor* input2,
                               TfLiteEvalTensor* output) {
  ArithmeticParams op_params = MakeQuantizedMulParams(data);
  const RuntimeShape input1_shape = tflite::micro::GetTensorShape(input1);
  const RuntimeShape input2_shape = tflite::micro::GetTensorShape(input2);
  const RuntimeShape output_shape = tflite::micro::GetTensorShape(output);
  const int32_t* input1_data = tflite::micro::GetTensorData<int32_t>(input1);
  const int32_t* input2_data = tflite::micro::GetTensorData<int32_t>(input2);
  int32_t* output_data = tflite::micro::GetTensorData<int32_t>(output);

  if (reference_ops::ProcessBroadcastShapes(input1_shape, input2_shape,
                                            &op_params)) {
    reference_ops::BroadcastMul4DSlow(op_params, input1_shape, input1_data,
                                      input2_shape, input2_data, output_shape,
                                      output_data);
  } else {
    reference_ops::Mul(op_params, input1_shape, input1_data, input2_shape,
                       input2_data, output_shape, output_data);
  }
}

TfLiteStatus EvalMulQuantizedReference(TfLiteContext* context, TfLiteNode* node,
                                       const OpDataMul* data,
                                       const TfLiteEvalTensor* input1,
                                       const TfLiteEvalTensor* input2,
                                       TfLiteEvalTensor* output) {
  TFLITE_DCHECK(data != nullptr);
  if (input1->type == kTfLiteInt8) {
    MulEvalReference<int8_t>(*data, input1, input2, output);
  } else if (input1->type == kTfLiteInt32) {
    MulEvalReference<int32_t>(*data, input1, input2, output);
  } else if (input1->type == kTfLiteInt16) {
    TF_LITE_ENSURE_EQ(context, data->input1_zero_point, 0);
    TF_LITE_ENSURE_EQ(context, data->input2_zero_point, 0);
    TF_LITE_ENSURE_EQ(context, data->output_zero_point, 0);
    MulEvalReference<int16_t>(*data, input1, input2, output);
  }
  return kTfLiteOk;
}

void EvalMulFloatReference(TfLiteContext* context, TfLiteNode* node,
                           TfLiteMulParams* params, const OpDataMul* data,
                           const TfLiteEvalTensor* input1,
                           const TfLiteEvalTensor* input2,
                           TfLiteEvalTensor* output) {
  TFLITE_DCHECK(data != nullptr);
  MulEvalReference<float>(*data, input1, input2, output);
}

}  // namespace micro
}  // namespace tflite
