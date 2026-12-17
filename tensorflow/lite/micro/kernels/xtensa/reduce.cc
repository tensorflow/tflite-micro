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

#include "tensorflow/lite/micro/kernels/internal/reference/reduce.h"

#include <new>

#include "tensorflow/lite/micro/builtin_op_data.h"
#include "tensorflow/lite/micro/kernels/internal/quantization_util.h"
#include "tensorflow/lite/micro/kernels/internal/reference/integer_ops/mean.h"
#include "tensorflow/lite/micro/kernels/internal/tensor_ctypes.h"
#include "tensorflow/lite/micro/kernels/internal/types.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/reduce.h"
#include "tensorflow/lite/micro/kernels/xtensa/xtensa.h"
#include "tensorflow/lite/micro/kernels/xtensa/xtensa_reduce.h"
#include "tensorflow/lite/micro/micro_common.h"
#include "tensorflow/lite/micro/micro_context.h"
#include "tensorflow/lite/micro/micro_utils.h"

namespace tflite {
namespace micro {
namespace {

void* XtensaInitReduce(TfLiteContext* context, const char* buffer,
                       size_t length) {
#if defined(VISION_P6)
  if (InitXtensaContext() != 0) {
    return nullptr;
  }
#endif
  void* data =
      context->AllocatePersistentBuffer(context, sizeof(XtensaReduceOpData));
  if (data == nullptr) {
    return nullptr;
  }
  return new (data) XtensaReduceOpData();
}

TfLiteStatus XtensaPrepareMax(TfLiteContext* context, TfLiteNode* node) {
  OpDataReduce* op_data =
      &(static_cast<XtensaReduceOpData*>(node->user_data)->reference_op_data);
  TF_LITE_ENSURE_OK(context, PrepareMinMaxHelper(context, node, op_data));
#if defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
  TF_LITE_ENSURE_OK(context, ReducePrepareMaxHifi(context, node));
#elif defined(VISION_P6)
  TF_LITE_ENSURE_OK(context, ReducePrepareVision(context, node));
#endif
  return kTfLiteOk;
}

TfLiteStatus XtensaPrepareMin(TfLiteContext* context, TfLiteNode* node) {
  OpDataReduce* op_data =
      &(static_cast<XtensaReduceOpData*>(node->user_data)->reference_op_data);
  TF_LITE_ENSURE_OK(context, PrepareMinMaxHelper(context, node, op_data));
  // P6 FLK library does not support REDUCE_MIN
  return kTfLiteOk;
}

TfLiteStatus XtensaPrepareMean(TfLiteContext* context, TfLiteNode* node) {
  TF_LITE_ENSURE(context, node->user_data != nullptr);
  OpDataReduce* op_data =
      &(static_cast<XtensaReduceOpData*>(node->user_data)->reference_op_data);
  TF_LITE_ENSURE_OK(context, PrepareMeanOrSumHelper(context, node, op_data));
#if defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
  TF_LITE_ENSURE_OK(context, ReducePrepareMeanHifi(context, node));
#endif
  return kTfLiteOk;
}

template <TfLiteType kType>
TfLiteStatus XtensaPrepareMeanTyped(TfLiteContext* context, TfLiteNode* node) {
  TF_LITE_ENSURE(context, node->user_data != nullptr);
  TF_LITE_ENSURE_EQ(context, NumInputs(node), 2);
  TF_LITE_ENSURE_EQ(context, NumOutputs(node), 1);

  MicroContext* micro_context = GetMicroContext(context);
  TfLiteTensor* input =
      micro_context->AllocateTempInputTensor(node, kReduceInputTensor);
  TF_LITE_ENSURE(context, input != nullptr);
  TfLiteTensor* output =
      micro_context->AllocateTempOutputTensor(node, kReduceOutputTensor);
  if (output == nullptr) {
    micro_context->DeallocateTempTfLiteTensor(input);
    return kTfLiteError;
  }
  const TfLiteType input_type = input->type;
  const TfLiteType output_type = output->type;
  micro_context->DeallocateTempTfLiteTensor(input);
  micro_context->DeallocateTempTfLiteTensor(output);

  TF_LITE_ENSURE_TYPES_EQ(context, input_type, kType);
  TF_LITE_ENSURE_TYPES_EQ(context, output_type, kType);

  if constexpr (kType == kTfLiteFloat32) {
    OpDataReduce* op_data =
        &(static_cast<XtensaReduceOpData*>(node->user_data)->reference_op_data);
    return PrepareMeanOrSumHelper(context, node, op_data);
  }
  return XtensaPrepareMean(context, node);
}

TfLiteStatus XtensaPrepareSum(TfLiteContext* context, TfLiteNode* node) {
  OpDataReduce* op_data =
      &(static_cast<XtensaReduceOpData*>(node->user_data)->reference_op_data);
  return PrepareMeanOrSumHelper(context, node, op_data);
}

TfLiteStatus XtensaPrepareAll(TfLiteContext* context, TfLiteNode* node) {
  OpDataReduce* op_data =
      &(static_cast<XtensaReduceOpData*>(node->user_data)->reference_op_data);
  TF_LITE_ENSURE_OK(context, PrepareAllHelper(context, node, op_data));
  return kTfLiteOk;
}

TfLiteStatus XtensaEvalMean(TfLiteContext* context, TfLiteNode* node) {
  XtensaReduceOpData* op_data_xtensa =
      static_cast<XtensaReduceOpData*>(node->user_data);
  OpDataReduce* op_data = &(op_data_xtensa->reference_op_data);
#if defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
  if (op_data_xtensa->is_hifi_supported) {
    return ReduceEvalMeanHifi(context, node, *op_data_xtensa);
  }
#endif
  return EvalMeanHelper(context, node, op_data);
}

TfLiteStatus XtensaEvalMeanFloat32(TfLiteContext* context, TfLiteNode* node) {
  TFLITE_DCHECK(node->user_data != nullptr);
  const XtensaReduceOpData* op_data_xtensa =
      static_cast<const XtensaReduceOpData*>(node->user_data);
  return MeanEvalReference<float>(context, node,
                                  op_data_xtensa->reference_op_data);
}

TfLiteStatus XtensaEvalMeanInt8(TfLiteContext* context, TfLiteNode* node) {
  TFLITE_DCHECK(node->user_data != nullptr);
  const XtensaReduceOpData* op_data_xtensa =
      static_cast<const XtensaReduceOpData*>(node->user_data);
#if defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
  if (op_data_xtensa->is_hifi_supported) {
    return ReduceEvalMeanInt8Hifi(context, node, *op_data_xtensa);
  }
#endif
  return MeanEvalReference<int8_t>(context, node,
                                   op_data_xtensa->reference_op_data);
}

TfLiteStatus XtensaEvalMeanInt16(TfLiteContext* context, TfLiteNode* node) {
  TFLITE_DCHECK(node->user_data != nullptr);
  const XtensaReduceOpData* op_data_xtensa =
      static_cast<const XtensaReduceOpData*>(node->user_data);
#if defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
  if (op_data_xtensa->is_hifi_supported) {
    return ReduceEvalMeanInt16Hifi(context, node, *op_data_xtensa);
  }
#endif
  return MeanEvalReference<int16_t>(context, node,
                                    op_data_xtensa->reference_op_data);
}

TfLiteStatus XtensaEvalMax(TfLiteContext* context, TfLiteNode* node) {
  XtensaReduceOpData* op_data_xtensa =
      static_cast<XtensaReduceOpData*>(node->user_data);
  OpDataReduce* op_data = &(op_data_xtensa->reference_op_data);

#if defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
  if (op_data_xtensa->is_hifi_supported) {
    return ReduceEvalMaxHifi(context, node, *op_data_xtensa);
  }
  return EvalMaxHelper(context, node, op_data);
#elif defined(VISION_P6)
  const TfLiteEvalTensor* input =
      tflite::micro::GetEvalInput(context, node, kReduceInputTensor);
  TfLiteEvalTensor* output =
      tflite::micro::GetEvalOutput(context, node, kReduceOutputTensor);

  switch (input->type) {
    case kTfLiteInt8:
      return ReduceEvalVision(*op_data_xtensa, input, output);
    default:
      // Use the reference EvalMax for all other cases.
      return EvalMaxHelper(context, node, op_data);
  }
#else
  return EvalMaxHelper(context, node, op_data);
#endif
}

TfLiteStatus XtensaEvalMin(TfLiteContext* context, TfLiteNode* node) {
  XtensaReduceOpData* op_data_xtensa =
      static_cast<XtensaReduceOpData*>(node->user_data);
  OpDataReduce* op_data = &(op_data_xtensa->reference_op_data);
  // P6 FLK library does not support REDUCE_MIN
  return EvalMinHelper(context, node, op_data);
}

TfLiteStatus XtensaEvalSum(TfLiteContext* context, TfLiteNode* node) {
  OpDataReduce* op_data =
      &(static_cast<XtensaReduceOpData*>(node->user_data)->reference_op_data);
  return EvalSumHelper(context, node, op_data);
}

TfLiteStatus XtensaEvalAll(TfLiteContext* context, TfLiteNode* node) {
  XtensaReduceOpData* op_data_xtensa =
      static_cast<XtensaReduceOpData*>(node->user_data);
  OpDataReduce* op_data = &(op_data_xtensa->reference_op_data);
  // P6 FLK library does not support REDUCE_MIN
  return EvalAllHelper(context, node, op_data);
}

}  // namespace

TFLMRegistration Register_MEAN() {
  return tflite::micro::RegisterOp(XtensaInitReduce, XtensaPrepareMean,
                                   XtensaEvalMean);
}

TFLMRegistration Register_MEAN_FLOAT32() {
  return tflite::micro::RegisterOp(XtensaInitReduce,
                                   XtensaPrepareMeanTyped<kTfLiteFloat32>,
                                   XtensaEvalMeanFloat32);
}

TFLMRegistration Register_MEAN_INT8() {
  return tflite::micro::RegisterOp(XtensaInitReduce,
                                   XtensaPrepareMeanTyped<kTfLiteInt8>,
                                   XtensaEvalMeanInt8);
}

TFLMRegistration Register_MEAN_INT16() {
  return tflite::micro::RegisterOp(XtensaInitReduce,
                                   XtensaPrepareMeanTyped<kTfLiteInt16>,
                                   XtensaEvalMeanInt16);
}

TFLMRegistration Register_REDUCE_MAX() {
  return tflite::micro::RegisterOp(XtensaInitReduce, XtensaPrepareMax,
                                   XtensaEvalMax);
}

TFLMRegistration Register_REDUCE_MIN() {
  return tflite::micro::RegisterOp(XtensaInitReduce, XtensaPrepareMin,
                                   XtensaEvalMin);
}

TFLMRegistration Register_SUM() {
  return tflite::micro::RegisterOp(XtensaInitReduce, XtensaPrepareSum,
                                   XtensaEvalSum);
}

TFLMRegistration Register_REDUCE_ALL() {
  return tflite::micro::RegisterOp(XtensaInitReduce, XtensaPrepareAll,
                                   XtensaEvalAll);
}

}  // namespace micro
}  // namespace tflite
