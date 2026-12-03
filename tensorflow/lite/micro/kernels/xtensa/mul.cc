/* Copyright 2026 The TensorFlow Authors. All Rights Reserved.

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

#include "tensorflow/lite/micro/kernels/mul.h"

#include <cstdint>

#include "tensorflow/lite/micro/compatibility.h"
#include "tensorflow/lite/micro/kernels/internal/quantization_util.h"
#include "tensorflow/lite/micro/kernels/internal/reference/process_broadcast_shapes.h"
#include "tensorflow/lite/micro/kernels/internal/tensor_ctypes.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/xtensa/xtensa.h"
#include "tensorflow/lite/micro/micro_common.h"
#include "tensorflow/lite/micro/micro_context.h"
#include "tensorflow/lite/micro/micro_log.h"

namespace tflite {
namespace micro {
namespace {

template <TfLiteType kType>
TfLiteStatus MulPrepareTyped(TfLiteContext* context, TfLiteNode* node) {
  TF_LITE_ENSURE(context, node->builtin_data != nullptr);
  TF_LITE_ENSURE(context, node->user_data != nullptr);
  TF_LITE_ENSURE_EQ(context, NumInputs(node), 2);
  TF_LITE_ENSURE_EQ(context, NumOutputs(node), 1);

  const TfLiteMulParams* params =
      static_cast<const TfLiteMulParams*>(node->builtin_data);
  OpDataMul* data = static_cast<OpDataMul*>(node->user_data);

  MicroContext* micro_context = GetMicroContext(context);
  TfLiteTensor* input1 =
      micro_context->AllocateTempInputTensor(node, kMulInput1Tensor);
  TF_LITE_ENSURE(context, input1 != nullptr);
  TfLiteTensor* input2 =
      micro_context->AllocateTempInputTensor(node, kMulInput2Tensor);
  if (input2 == nullptr) {
    micro_context->DeallocateTempTfLiteTensor(input1);
    return kTfLiteError;
  }
  TfLiteTensor* output =
      micro_context->AllocateTempOutputTensor(node, kMulOutputTensor);
  if (output == nullptr) {
    micro_context->DeallocateTempTfLiteTensor(input1);
    micro_context->DeallocateTempTfLiteTensor(input2);
    return kTfLiteError;
  }

  const TfLiteType input1_type = input1->type;
  const TfLiteType input2_type = input2->type;
  const TfLiteType output_type = output->type;

  TfLiteStatus status = kTfLiteOk;
  if (input1_type == kType && input2_type == kType && output_type == kType) {
    if constexpr (kType == kTfLiteInt8 || kType == kTfLiteInt16) {
      status = CalculateActivationRangeQuantized(
          context, params->activation, output, &data->output_activation_min,
          &data->output_activation_max);
      if (status == kTfLiteOk) {
        double real_multiplier = static_cast<double>(input1->params.scale) *
                                 static_cast<double>(input2->params.scale) /
                                 static_cast<double>(output->params.scale);
        QuantizeMultiplier(real_multiplier, &data->output_multiplier,
                           &data->output_shift);
        data->input1_zero_point = input1->params.zero_point;
        data->input2_zero_point = input2->params.zero_point;
        data->output_zero_point = output->params.zero_point;
      }
    } else if constexpr (kType == kTfLiteInt32) {
      CalculateActivationRange(params->activation, &data->output_activation_min,
                               &data->output_activation_max);
    } else {
      CalculateActivationRange(params->activation,
                               &data->output_activation_min_f32,
                               &data->output_activation_max_f32);
    }
  }

  micro_context->DeallocateTempTfLiteTensor(input1);
  micro_context->DeallocateTempTfLiteTensor(input2);
  micro_context->DeallocateTempTfLiteTensor(output);

  TF_LITE_ENSURE_TYPES_EQ(context, input1_type, kType);
  TF_LITE_ENSURE_TYPES_EQ(context, input2_type, kType);
  TF_LITE_ENSURE_TYPES_EQ(context, output_type, kType);
  TF_LITE_ENSURE_STATUS(status);

  if constexpr (kType == kTfLiteInt16) {
    TF_LITE_ENSURE_EQ(context, data->input1_zero_point, 0);
    TF_LITE_ENSURE_EQ(context, data->input2_zero_point, 0);
    TF_LITE_ENSURE_EQ(context, data->output_zero_point, 0);
  }
  return kTfLiteOk;
}

TfLiteStatus EvalInt8Impl(const OpDataMul& data, const TfLiteEvalTensor* input1,
                          const TfLiteEvalTensor* input2,
                          TfLiteEvalTensor* output) {
#if defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
  const RuntimeShape extended_input1_shape =
      RuntimeShape::ExtendedShape(4, tflite::micro::GetTensorShape(input1));
  const RuntimeShape extended_input2_shape =
      RuntimeShape::ExtendedShape(4, tflite::micro::GetTensorShape(input2));
  const RuntimeShape extended_output_shape =
      RuntimeShape::ExtendedShape(4, tflite::micro::GetTensorShape(output));

  const int err = xa_nn_elm_mul_broadcast_4D_asym8sxasym8s_asym8s(
      tflite::micro::GetTensorData<int8_t>(output),
      extended_output_shape.DimsData(), data.output_zero_point,
      data.output_shift, data.output_multiplier, data.output_activation_min,
      data.output_activation_max, tflite::micro::GetTensorData<int8_t>(input1),
      extended_input1_shape.DimsData(), -data.input1_zero_point,
      tflite::micro::GetTensorData<int8_t>(input2),
      extended_input2_shape.DimsData(), -data.input2_zero_point);
  return err == 0 ? kTfLiteOk : kTfLiteError;
#else
  MulEvalReference<int8_t>(data, input1, input2, output);
  return kTfLiteOk;
#endif  // defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
}

TfLiteStatus EvalInt16Impl(const OpDataMul& data,
                           const TfLiteEvalTensor* input1,
                           const TfLiteEvalTensor* input2,
                           TfLiteEvalTensor* output) {
#if defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
  const RuntimeShape extended_input1_shape =
      RuntimeShape::ExtendedShape(4, tflite::micro::GetTensorShape(input1));
  const RuntimeShape extended_input2_shape =
      RuntimeShape::ExtendedShape(4, tflite::micro::GetTensorShape(input2));
  const RuntimeShape extended_output_shape =
      RuntimeShape::ExtendedShape(4, tflite::micro::GetTensorShape(output));

  const int err = xa_nn_elm_mul_broadcast_4D_sym16sxsym16s_sym16s(
      tflite::micro::GetTensorData<int16_t>(output),
      extended_output_shape.DimsData(), data.output_shift,
      data.output_multiplier, data.output_activation_min,
      data.output_activation_max, tflite::micro::GetTensorData<int16_t>(input1),
      extended_input1_shape.DimsData(),
      tflite::micro::GetTensorData<int16_t>(input2),
      extended_input2_shape.DimsData());
  return err == 0 ? kTfLiteOk : kTfLiteError;
#else
  MulEvalReference<int16_t>(data, input1, input2, output);
  return kTfLiteOk;
#endif  // defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
}

TfLiteStatus EvalInt32Impl(const OpDataMul& data,
                           const TfLiteEvalTensor* input1,
                           const TfLiteEvalTensor* input2,
                           TfLiteEvalTensor* output) {
  MulEvalReference<int32_t>(data, input1, input2, output);
  return kTfLiteOk;
}

#if defined(INCLUDE_FLOAT_OPT) && (defined(HIFI4) || defined(HIFI5))
TfLiteStatus EvalMulFloatHiFi(const OpDataMul& data,
                              const TfLiteEvalTensor* input1,
                              const TfLiteEvalTensor* input2,
                              TfLiteEvalTensor* output) {
  const RuntimeShape& input1_shape = tflite::micro::GetTensorShape(input1);
  const RuntimeShape& input2_shape = tflite::micro::GetTensorShape(input2);
  const RuntimeShape& output_shape = tflite::micro::GetTensorShape(output);
  const int flat_size =
      MatchingElementsSize(input1_shape, input2_shape, output_shape);

  int err = xa_nn_elm_mul_f32xf32_f32(
      tflite::micro::GetTensorData<float>(output),
      tflite::micro::GetTensorData<float>(input1),
      tflite::micro::GetTensorData<float>(input2), flat_size);
  if (err != 0) {
    return kTfLiteError;
  }

  err = xa_nn_vec_activation_min_max_f32_f32(
      tflite::micro::GetTensorData<float>(output),
      tflite::micro::GetTensorData<float>(output),
      data.output_activation_min_f32, data.output_activation_max_f32,
      flat_size);
  return err == 0 ? kTfLiteOk : kTfLiteError;
}
#endif  // defined(INCLUDE_FLOAT_OPT) && (defined(HIFI4) || defined(HIFI5))

TfLiteStatus EvalFloat32Impl(const OpDataMul& data,
                             const TfLiteEvalTensor* input1,
                             const TfLiteEvalTensor* input2,
                             TfLiteEvalTensor* output) {
#if defined(INCLUDE_FLOAT_OPT) && (defined(HIFI4) || defined(HIFI5))
  ArithmeticParams op_params = {};
  const bool need_broadcast = reference_ops::ProcessBroadcastShapes(
      tflite::micro::GetTensorShape(input1),
      tflite::micro::GetTensorShape(input2), &op_params);
  if (!need_broadcast) {
    return EvalMulFloatHiFi(data, input1, input2, output);
  }
#endif  // defined(INCLUDE_FLOAT_OPT) && (defined(HIFI4) || defined(HIFI5))
  MulEvalReference<float>(data, input1, input2, output);
  return kTfLiteOk;
}

TfLiteStatus MulEval(TfLiteContext* context, TfLiteNode* node) {
  TFLITE_DCHECK(node->user_data != nullptr);
  const OpDataMul& data = *(static_cast<const OpDataMul*>(node->user_data));

  const TfLiteEvalTensor* input1 =
      tflite::micro::GetEvalInput(context, node, kMulInput1Tensor);
  const TfLiteEvalTensor* input2 =
      tflite::micro::GetEvalInput(context, node, kMulInput2Tensor);
  TfLiteEvalTensor* output =
      tflite::micro::GetEvalOutput(context, node, kMulOutputTensor);

  switch (input1->type) {
    case kTfLiteInt8:
      return EvalInt8Impl(data, input1, input2, output);
    case kTfLiteInt16:
      return EvalInt16Impl(data, input1, input2, output);
    case kTfLiteInt32:
      return EvalInt32Impl(data, input1, input2, output);
    case kTfLiteFloat32:
      return EvalFloat32Impl(data, input1, input2, output);
    default:
      MicroPrintf("Type %s (%d) not supported.",
                  TfLiteTypeGetName(input1->type), input1->type);
      return kTfLiteError;
  }
}

TfLiteStatus MulEvalFloat32(TfLiteContext* context, TfLiteNode* node) {
  TFLITE_DCHECK(node->user_data != nullptr);
  const OpDataMul& data = *(static_cast<const OpDataMul*>(node->user_data));
  const TfLiteEvalTensor* input1 =
      tflite::micro::GetEvalInput(context, node, kMulInput1Tensor);
  const TfLiteEvalTensor* input2 =
      tflite::micro::GetEvalInput(context, node, kMulInput2Tensor);
  TfLiteEvalTensor* output =
      tflite::micro::GetEvalOutput(context, node, kMulOutputTensor);
  return EvalFloat32Impl(data, input1, input2, output);
}

TfLiteStatus MulEvalInt8(TfLiteContext* context, TfLiteNode* node) {
  TFLITE_DCHECK(node->user_data != nullptr);
  const OpDataMul& data = *(static_cast<const OpDataMul*>(node->user_data));
  const TfLiteEvalTensor* input1 =
      tflite::micro::GetEvalInput(context, node, kMulInput1Tensor);
  const TfLiteEvalTensor* input2 =
      tflite::micro::GetEvalInput(context, node, kMulInput2Tensor);
  TfLiteEvalTensor* output =
      tflite::micro::GetEvalOutput(context, node, kMulOutputTensor);
  return EvalInt8Impl(data, input1, input2, output);
}

TfLiteStatus MulEvalInt16(TfLiteContext* context, TfLiteNode* node) {
  TFLITE_DCHECK(node->user_data != nullptr);
  const OpDataMul& data = *(static_cast<const OpDataMul*>(node->user_data));
  const TfLiteEvalTensor* input1 =
      tflite::micro::GetEvalInput(context, node, kMulInput1Tensor);
  const TfLiteEvalTensor* input2 =
      tflite::micro::GetEvalInput(context, node, kMulInput2Tensor);
  TfLiteEvalTensor* output =
      tflite::micro::GetEvalOutput(context, node, kMulOutputTensor);
  return EvalInt16Impl(data, input1, input2, output);
}

TfLiteStatus MulEvalInt32(TfLiteContext* context, TfLiteNode* node) {
  TFLITE_DCHECK(node->user_data != nullptr);
  const OpDataMul& data = *(static_cast<const OpDataMul*>(node->user_data));
  const TfLiteEvalTensor* input1 =
      tflite::micro::GetEvalInput(context, node, kMulInput1Tensor);
  const TfLiteEvalTensor* input2 =
      tflite::micro::GetEvalInput(context, node, kMulInput2Tensor);
  TfLiteEvalTensor* output =
      tflite::micro::GetEvalOutput(context, node, kMulOutputTensor);
  return EvalInt32Impl(data, input1, input2, output);
}

}  // namespace

TFLMRegistration Register_MUL() {
  return tflite::micro::RegisterOp(MulInit, MulPrepare, MulEval);
}

TFLMRegistration Register_MUL_FLOAT32() {
  return tflite::micro::RegisterOp(MulInit, MulPrepareTyped<kTfLiteFloat32>,
                                   MulEvalFloat32);
}

TFLMRegistration Register_MUL_INT8() {
  return tflite::micro::RegisterOp(MulInit, MulPrepareTyped<kTfLiteInt8>,
                                   MulEvalInt8);
}

TFLMRegistration Register_MUL_INT16() {
  return tflite::micro::RegisterOp(MulInit, MulPrepareTyped<kTfLiteInt16>,
                                   MulEvalInt16);
}

TFLMRegistration Register_MUL_INT32() {
  return tflite::micro::RegisterOp(MulInit, MulPrepareTyped<kTfLiteInt32>,
                                   MulEvalInt32);
}

}  // namespace micro
}  // namespace tflite
