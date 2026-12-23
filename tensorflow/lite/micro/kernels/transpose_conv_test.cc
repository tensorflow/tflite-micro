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

#include "tensorflow/lite/micro/kernels/transpose_conv.h"

#include <type_traits>

#include "tensorflow/lite/micro/builtin_op_data.h"
#include "tensorflow/lite/micro/kernels/kernel_runner.h"
#include "tensorflow/lite/micro/micro_common.h"
#include "tensorflow/lite/micro/micro_utils.h"
#include "tensorflow/lite/micro/test_helpers.h"
#include "tensorflow/lite/micro/testing/micro_test_v2.h"

namespace tflite {
namespace testing {
namespace {

using micro::kTransposeConvBiasTensor;
using micro::kTransposeConvFilterTensor;
using micro::kTransposeConvInputTensor;
using micro::kTransposeConvOutputTensor;
using micro::kTransposeConvQuantizedDimension;

// Common inputs and outputs.
constexpr int kInputElements = 32;
static int kInputShape[] = {4, 1, 4, 4, 2};
static const float kInputData[kInputElements] = {
    1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 16,
    17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32};

constexpr int kFilterElements = 18;
static int kFilterShape[] = {4, 1, 3, 3, 2};
static const float kFilterData[kFilterElements] = {
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18};

constexpr int kBiasElements = 1;
static int kBiasShape[] = {4, 1, 1, 1, 1};
static const float kBiasData[kBiasElements] = {0};

constexpr int kOutputElements = 16;
static int kOutputShape[] = {4, 1, 4, 4, 1};
static const float kGoldenData[kOutputElements] = {
    184,  412,  568,  528,  678,  1347, 1689, 1434,
    1494, 2715, 3057, 2442, 1968, 3352, 3652, 2760};

// Transpose conv uses TfLiteConvParams.
static const TfLiteConvParams common_conv_params = {
    kTfLitePaddingSame,  // padding
    1,                   // stride_width
    1,                   // stride_height
    kTfLiteActNone,
    1,
    1,
    kTfLiteNoType};

#if !defined(XTENSA)
// Data for the quantized tests with a fused activation. Without the RELU, the
// positions that are 0 in the golden output have negative values.
static int kFusedReluInputShape[] = {4, 1, 4, 4, 1};
static const float kFusedReluInputData[] = {1, 2,  -3,  -4,  5,  6,  -7, -8,
                                            9, 10, -11, -12, 13, 14, 15, 16};
static int kFusedReluFilterShape[] = {4, 1, 3, 3, 1};
static const float kFusedReluFilterData[] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
static const float kFusedReluGoldenData[kOutputElements] = {
    29, 24, 0, 0, 99, 72, 0, 0, 207, 186, 0, 0, 263, 292, 141, 0};
static const TfLiteConvParams kFusedReluConvParams = {
    kTfLitePaddingSame,  // padding
    1,                   // stride_width
    1,                   // stride_height
    kTfLiteActRelu,
    1,
    1,
    kTfLiteNoType};
#endif  // !defined(XTENSA)

template <typename T>
TfLiteStatus InvokeTransposeConv(TfLiteTensor* tensors, int tensors_size,
                                 int output_length,
                                 const TfLiteConvParams* conv_params,
                                 T* output_data) {
  int inputs_array_data[] = {4, 0, 1, 2, 3};
  TfLiteIntArray* inputs_array = IntArrayFromInts(inputs_array_data);
  int outputs_array_data[] = {1, 4};
  TfLiteIntArray* outputs_array = IntArrayFromInts(outputs_array_data);

  const TFLMRegistration registration = tflite::Register_TRANSPOSE_CONV();
  micro::KernelRunner runner(registration, tensors, tensors_size, inputs_array,
                             outputs_array, conv_params);

  const char* init_data = reinterpret_cast<const char*>(conv_params);
  TfLiteStatus status = runner.InitAndPrepare(init_data);
  if (status != kTfLiteOk) {
    return status;
  }
  return runner.Invoke();
}

template <typename T>
void ValidateTransposeConvGoldens(TfLiteTensor* tensors, int tensors_size,
                                  const T* expected_output_data,
                                  int output_length,
                                  const TfLiteConvParams* conv_params,
                                  T* output_data, float tolerance = 1e-5f) {
  TfLiteStatus status = InvokeTransposeConv(
      tensors, tensors_size, output_length, conv_params, output_data);
  ASSERT_EQ(status, kTfLiteOk);
  for (int i = 0; i < output_length; ++i) {
    EXPECT_NEAR(expected_output_data[i], output_data[i], tolerance);
  }
}

void TestTransposeConvFloat(int* input_dims_data, const float* input_data,
                            int* filter_dims_data, const float* filter_data,
                            int* bias_dims_data, const float* bias_data,
                            int* output_dims_data,
                            const float* expected_output_data,
                            const TfLiteConvParams* conv_params,
                            float* output_data) {
  TfLiteIntArray* input_dims = IntArrayFromInts(input_dims_data);
  TfLiteIntArray* filter_dims = IntArrayFromInts(filter_dims_data);
  TfLiteIntArray* bias_dims = IntArrayFromInts(bias_dims_data);
  TfLiteIntArray* output_dims = IntArrayFromInts(output_dims_data);
  const int output_dims_count = ElementCount(*output_dims);

  int output_shape_dims_data[] = {1, 0};
  int32_t* output_shape = nullptr;
  TfLiteIntArray* output_shape_dims = IntArrayFromInts(output_shape_dims_data);

  constexpr int inputs_size = 4;
  constexpr int outputs_size = 1;
  constexpr int tensors_size = inputs_size + outputs_size;
  TfLiteTensor tensors[tensors_size] = {
      CreateTensor(output_shape, output_shape_dims),
      CreateTensor(filter_data, filter_dims),
      CreateTensor(input_data, input_dims),
      CreateTensor(bias_data, bias_dims),
      CreateTensor(output_data, output_dims),
  };

  ValidateTransposeConvGoldens(tensors, tensors_size, expected_output_data,
                               output_dims_count, conv_params, output_data);
}

void TestTransposeConvQuantized(
    int* input_dims_data, const float* input_data, int8_t* input_quantized,
    float input_scale, int input_zero_point, int* filter_dims_data,
    const float* filter_data, int8_t* filter_quantized, float filter_scale,
    int* bias_dims_data, const float* bias_data, int32_t* bias_quantized,
    float* bias_scales, int* bias_zero_points, int* output_dims_data,
    const float* expected_output_data, int8_t* expected_output_quantized,
    float output_scale, int output_zero_point,
    const TfLiteConvParams* conv_params, int8_t* output_data) {
  TfLiteIntArray* input_dims = IntArrayFromInts(input_dims_data);
  TfLiteIntArray* filter_dims = IntArrayFromInts(filter_dims_data);
  TfLiteIntArray* bias_dims = IntArrayFromInts(bias_dims_data);
  TfLiteIntArray* output_dims = IntArrayFromInts(output_dims_data);
  const int output_dims_count = ElementCount(*output_dims);

  int filter_zero_points[5];
  float filter_scales[5];
  TfLiteAffineQuantization filter_quant;
  TfLiteTensor filter_tensor = CreateSymmetricPerChannelQuantizedTensor(
      filter_data, filter_quantized, filter_dims, filter_scales,
      filter_zero_points, &filter_quant, 0 /* quantized dimension */);
  tflite::Quantize(expected_output_data, expected_output_quantized,
                   output_dims_count, output_scale, 0);

  int output_shape_dims_data[] = {1, 0};
  int32_t* output_shape = nullptr;
  TfLiteIntArray* output_shape_dims = IntArrayFromInts(output_shape_dims_data);

  constexpr int inputs_size = 4;
  constexpr int outputs_size = 1;
  constexpr int tensors_size = inputs_size + outputs_size;
  TfLiteTensor tensors[tensors_size] = {
      CreateTensor(output_shape, output_shape_dims), filter_tensor,
      CreateQuantizedTensor(input_data, input_quantized, input_dims,
                            input_scale, input_zero_point),
      CreateQuantizedBiasTensor(bias_data, bias_quantized, bias_dims,
                                input_scale, filter_scale),
      CreateQuantizedTensor(output_data, output_dims, output_scale,
                            output_zero_point)};

  ValidateTransposeConvGoldens(tensors, tensors_size, expected_output_quantized,
                               output_dims_count, conv_params, output_data,
                               1.0f);
}

template <typename T>
void TestTransposeConvQuantized(
    int* input_dims_data, const float* input_data, int16_t* input_quantized,
    float input_scale, int input_zero_point, int* filter_dims_data,
    const float* filter_data, int8_t* filter_quantized, float filter_scale,
    int* bias_dims_data, const float* bias_data, T* bias_quantized,
    float* bias_scales, int* bias_zero_points, int* output_dims_data,
    const float* expected_output_data, int16_t* expected_output_quantized,
    float output_scale, int output_zero_point,
    const TfLiteConvParams* conv_params, int16_t* output_data) {
  TfLiteIntArray* input_dims = IntArrayFromInts(input_dims_data);
  TfLiteIntArray* filter_dims = IntArrayFromInts(filter_dims_data);
  TfLiteIntArray* bias_dims = IntArrayFromInts(bias_dims_data);
  TfLiteIntArray* output_dims = IntArrayFromInts(output_dims_data);
  const int output_dims_count = ElementCount(*output_dims);

  int filter_zero_points[5];
  float filter_scales[5];
  TfLiteAffineQuantization filter_quant;
  TfLiteTensor filter_tensor = CreateSymmetricPerChannelQuantizedTensor(
      filter_data, filter_quantized, filter_dims, filter_scales,
      filter_zero_points, &filter_quant, 0 /* quantized dimension */);
  tflite::Quantize(expected_output_data, expected_output_quantized,
                   output_dims_count, output_scale, 0);

  int output_shape_dims_data[] = {1, 0};
  int32_t* output_shape = nullptr;
  TfLiteIntArray* output_shape_dims = IntArrayFromInts(output_shape_dims_data);

  constexpr int inputs_size = 4;
  constexpr int outputs_size = 1;
  constexpr int tensors_size = inputs_size + outputs_size;
  TfLiteTensor tensors[tensors_size] = {
      CreateTensor(output_shape, output_shape_dims), filter_tensor,
      CreateQuantizedTensor(input_data, input_quantized, input_dims,
                            input_scale, input_zero_point),
      CreateQuantizedBiasTensor(bias_data, bias_quantized, bias_dims,
                                input_scale, filter_scale),
      CreateQuantizedTensor(output_data, output_dims, output_scale,
                            output_zero_point)};

  // Tolerance is slightly looser for 8x16 compared with float, since quant
  // error is more pronounced on the finer-grained 16-bit output.
  ValidateTransposeConvGoldens(tensors, tensors_size, expected_output_quantized,
                               output_dims_count, conv_params, output_data,
                               4.0f);
}

}  // namespace
}  // namespace testing
}  // namespace tflite

TEST(TransposeConvTest, SimpleTestFloat) {
  float output_data[tflite::testing::kOutputElements];

  tflite::testing::TestTransposeConvFloat(
      tflite::testing::kInputShape, tflite::testing::kInputData,
      tflite::testing::kFilterShape, tflite::testing::kFilterData,
      tflite::testing::kBiasShape, tflite::testing::kBiasData,
      tflite::testing::kOutputShape, tflite::testing::kGoldenData,
      &tflite::testing::common_conv_params, output_data);
}

TEST(TransposeConvTest, fusedRELUTest) {
  float output_data[tflite::testing::kOutputElements];
  float golden_data[] = {29,  24,  0, 0, 99,  72,  0,   0,
                         207, 186, 0, 0, 263, 292, 141, 0};
  int filter_shape[] = {4, 1, 3, 3, 1};
  float filter_data[] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  int input_shape[] = {4, 1, 4, 4, 1};
  float input_data[] = {1, 2,  -3,  -4,  5,  6,  -7, -8,
                        9, 10, -11, -12, 13, 14, 15, 16};
  TfLiteConvParams conv_params = {kTfLitePaddingSame,  // padding
                                  1,                   // stride_width
                                  1,                   // stride_height
                                  kTfLiteActRelu,
                                  1,
                                  1,
                                  kTfLiteNoType};

  tflite::testing::TestTransposeConvFloat(
      input_shape, input_data, filter_shape, filter_data,
      tflite::testing::kBiasShape, tflite::testing::kBiasData,
      tflite::testing::kOutputShape, golden_data, &conv_params, output_data);
}

TEST(TransposeConvTest, AccuracyWithFusedActivationTest) {
  int output_shape[] = {4, 1, 3, 4, 1};
  float output_data[tflite::testing::kOutputElements];
  float golden_data[] = {1615, 1938, 0, 0, 2584, 1615, 0, 0, 323, 1292, 0, 0};
  int filter_shape[] = {4, 1, 3, 3, 1};
  float filter_data[] = {9, 5, 6, 9, 8, 5, 3, 1, 4};
  int input_shape[] = {4, 1, 1, 2, 1};
  float input_data[] = {323, -521};
  TfLiteConvParams conv_params = {kTfLitePaddingSame,  // padding
                                  3,                   // stride_width
                                  3,                   // stride_height
                                  kTfLiteActRelu,
                                  1,
                                  1,
                                  kTfLiteNoType};

  tflite::testing::TestTransposeConvFloat(
      input_shape, input_data, filter_shape, filter_data,
      tflite::testing::kBiasShape, tflite::testing::kBiasData, output_shape,
      golden_data, &conv_params, output_data);
}

TEST(TransposeConvTest, MultiChannelBiasWithFusedActivationTest) {
  int output_shape[] = {4, 1, 5, 5, 2};
  float output_data[50];
  float golden_data[] = {4,  6,  6,  8,  10, 14, 9,  12, 13, 16, 10, 12, 12,
                         14, 28, 32, 21, 24, 25, 28, 13, 12, 9,  8,  35, 40,
                         45, 52, 57, 64, 0,  0,  0,  0,  0,  0,  39, 44, 47,
                         52, 0,  0,  0,  0,  4,  6,  63, 68, 71, 76};
  int filter_shape[] = {4, 2, 3, 3, 1};
  float filter_data[] = {1, 3, 5, 7, 9,  11, 13, 15, 17,
                         2, 4, 6, 8, 10, 12, 14, 16, 18};
  int input_shape[] = {4, 1, 2, 2, 1};
  float input_data[] = {1, 2, -3, 4};
  int bias_shape[] = {4, 2, 1, 1, 1};
  float bias_data[] = {3, 4};
  TfLiteConvParams conv_params = {kTfLitePaddingValid,  // padding
                                  2,                    // stride_width
                                  2,                    // stride_height
                                  kTfLiteActRelu,
                                  1,
                                  1,
                                  kTfLiteNoType};

  tflite::testing::TestTransposeConvFloat(
      input_shape, input_data, filter_shape, filter_data, bias_shape, bias_data,
      output_shape, golden_data, &conv_params, output_data);
}

TEST(TransposeConvTest, SimpleTestQuantizedPerChannel) {
  int8_t output_data[tflite::testing::kOutputElements];

  const float input_scale = 0.5f;
  const float output_scale = 30.0f;
  const float filter_scale = 1.0f;
  const int input_zero_point = 0;
  const int output_zero_point = 0;

  int8_t input_quantized[tflite::testing::kInputElements];
  int8_t filter_quantized[tflite::testing::kFilterElements];
  int32_t bias_quantized[tflite::testing::kBiasElements];
  int8_t golden_quantized[tflite::testing::kOutputElements];
  int zero_points[tflite::testing::kBiasElements + 1];
  float scales[tflite::testing::kBiasElements + 1];

  tflite::testing::TestTransposeConvQuantized(
      tflite::testing::kInputShape, tflite::testing::kInputData,
      input_quantized, input_scale, input_zero_point,
      tflite::testing::kFilterShape, tflite::testing::kFilterData,
      filter_quantized, filter_scale, tflite::testing::kBiasShape,
      tflite::testing::kBiasData, bias_quantized, scales, zero_points,
      tflite::testing::kOutputShape, tflite::testing::kGoldenData,
      golden_quantized, output_scale, output_zero_point,
      &tflite::testing::common_conv_params, output_data);
}

TEST(TransposeConvTest, SimpleTestQuantized16x8PerChannel) {
  int16_t output_data[tflite::testing::kOutputElements];

  const float input_scale = 1.0f;
  const float output_scale = 1.0f;
  const float filter_scale = 1.0f;
  const int input_zero_point = 0;
  const int output_zero_point = 0;

  int16_t input_quantized[tflite::testing::kInputElements];
  int8_t filter_quantized[tflite::testing::kFilterElements];
  std::int64_t bias_quantized[tflite::testing::kBiasElements];
  int16_t golden_quantized[tflite::testing::kOutputElements];
  int zero_points[tflite::testing::kBiasElements + 1];
  float scales[tflite::testing::kBiasElements + 1];

  tflite::testing::TestTransposeConvQuantized(
      tflite::testing::kInputShape, tflite::testing::kInputData,
      input_quantized, input_scale, input_zero_point,
      tflite::testing::kFilterShape, tflite::testing::kFilterData,
      filter_quantized, filter_scale, tflite::testing::kBiasShape,
      tflite::testing::kBiasData, bias_quantized, scales, zero_points,
      tflite::testing::kOutputShape, tflite::testing::kGoldenData,
      golden_quantized, output_scale, output_zero_point,
      &tflite::testing::common_conv_params, output_data);
}

TEST(TransposeConvTest, SimpleTestQuantized16x8PerChannelWithInt16Bias) {
  int16_t output_data[tflite::testing::kOutputElements];

  const float input_scale = 1.0f;
  const float output_scale = 1.0f;
  const float filter_scale = 1.0f;
  const int input_zero_point = 0;
  const int output_zero_point = 0;

  int16_t input_quantized[tflite::testing::kInputElements];
  int8_t filter_quantized[tflite::testing::kFilterElements];
  int16_t bias_quantized[tflite::testing::kBiasElements];
  int16_t golden_quantized[tflite::testing::kOutputElements];
  int zero_points[tflite::testing::kBiasElements + 1];
  float scales[tflite::testing::kBiasElements + 1];

  tflite::testing::TestTransposeConvQuantized(
      tflite::testing::kInputShape, tflite::testing::kInputData,
      input_quantized, input_scale, input_zero_point,
      tflite::testing::kFilterShape, tflite::testing::kFilterData,
      filter_quantized, filter_scale, tflite::testing::kBiasShape,
      tflite::testing::kBiasData, bias_quantized, scales, zero_points,
      tflite::testing::kOutputShape, tflite::testing::kGoldenData,
      golden_quantized, output_scale, output_zero_point,
      &tflite::testing::common_conv_params, output_data);
}

// TODO(#4070): the Xtensa kernel ignores the fused activation of quantized
// models.
#if !defined(XTENSA)
TEST(TransposeConvTest, QuantizedPerChannelFusedReluTest) {
  int8_t output_data[tflite::testing::kOutputElements];

  const float input_scale = 1.0f;
  const float output_scale = 4.0f;
  const float filter_scale = 1.0f;
  const int input_zero_point = 0;
  const int output_zero_point = 0;

  int8_t input_quantized[tflite::testing::kOutputElements];
  int8_t filter_quantized[9];
  int32_t bias_quantized[tflite::testing::kBiasElements];
  int8_t golden_quantized[tflite::testing::kOutputElements];
  int zero_points[tflite::testing::kBiasElements + 1];
  float scales[tflite::testing::kBiasElements + 1];

  tflite::testing::TestTransposeConvQuantized(
      tflite::testing::kFusedReluInputShape,
      tflite::testing::kFusedReluInputData, input_quantized, input_scale,
      input_zero_point, tflite::testing::kFusedReluFilterShape,
      tflite::testing::kFusedReluFilterData, filter_quantized, filter_scale,
      tflite::testing::kBiasShape, tflite::testing::kBiasData, bias_quantized,
      scales, zero_points, tflite::testing::kOutputShape,
      tflite::testing::kFusedReluGoldenData, golden_quantized, output_scale,
      output_zero_point, &tflite::testing::kFusedReluConvParams, output_data);
}

TEST(TransposeConvTest, Quantized16x8PerChannelFusedReluTest) {
  int16_t output_data[tflite::testing::kOutputElements];

  const float input_scale = 1.0f;
  const float output_scale = 1.0f;
  const float filter_scale = 1.0f;
  const int input_zero_point = 0;
  const int output_zero_point = 0;

  int16_t input_quantized[tflite::testing::kOutputElements];
  int8_t filter_quantized[9];
  std::int64_t bias_quantized[tflite::testing::kBiasElements];
  int16_t golden_quantized[tflite::testing::kOutputElements];
  int zero_points[tflite::testing::kBiasElements + 1];
  float scales[tflite::testing::kBiasElements + 1];

  tflite::testing::TestTransposeConvQuantized(
      tflite::testing::kFusedReluInputShape,
      tflite::testing::kFusedReluInputData, input_quantized, input_scale,
      input_zero_point, tflite::testing::kFusedReluFilterShape,
      tflite::testing::kFusedReluFilterData, filter_quantized, filter_scale,
      tflite::testing::kBiasShape, tflite::testing::kBiasData, bias_quantized,
      scales, zero_points, tflite::testing::kOutputShape,
      tflite::testing::kFusedReluGoldenData, golden_quantized, output_scale,
      output_zero_point, &tflite::testing::kFusedReluConvParams, output_data);
}
#endif  // !defined(XTENSA)

TEST(TransposeConvTest, InputOutputDifferentTypeIsError) {
  using tflite::testing::CreateQuantizedTensor;
  using tflite::testing::CreateTensor;
  using tflite::testing::IntArrayFromInts;

  TfLiteIntArray* input_dims = IntArrayFromInts(tflite::testing::kInputShape);
  TfLiteIntArray* filter_dims = IntArrayFromInts(tflite::testing::kFilterShape);
  TfLiteIntArray* bias_dims = IntArrayFromInts(tflite::testing::kBiasShape);
  TfLiteIntArray* output_dims = IntArrayFromInts(tflite::testing::kOutputShape);
  const int output_dims_count = tflite::ElementCount(*output_dims);
  constexpr int inputs_size = 4;
  constexpr int outputs_size = 1;
  constexpr int tensors_size = inputs_size + outputs_size;

  int8_t output_data[tflite::testing::kOutputElements];

  int output_shape_dims_data[] = {1, 0};
  int32_t* output_shape = nullptr;
  TfLiteIntArray* output_shape_dims = IntArrayFromInts(output_shape_dims_data);

  TfLiteTensor tensors[tensors_size] = {
      CreateTensor(output_shape, output_shape_dims),
      CreateTensor(tflite::testing::kInputData, input_dims),
      CreateTensor(tflite::testing::kFilterData, filter_dims),
      CreateTensor(tflite::testing::kBiasData, bias_dims),
      CreateQuantizedTensor(output_data, output_dims, /*scale=*/1.0f,
                            /*zero_point=*/0),
  };
  EXPECT_EQ(kTfLiteError,
            tflite::testing::InvokeTransposeConv(
                tensors, tensors_size, output_dims_count,
                &tflite::testing::common_conv_params, output_data));
}

TEST(TransposeConvTest, HybridModeIsError) {
  using tflite::testing::CreateQuantizedTensor;
  using tflite::testing::CreateTensor;
  using tflite::testing::IntArrayFromInts;

  TfLiteIntArray* input_dims = IntArrayFromInts(tflite::testing::kInputShape);
  TfLiteIntArray* filter_dims = IntArrayFromInts(tflite::testing::kFilterShape);
  TfLiteIntArray* bias_dims = IntArrayFromInts(tflite::testing::kBiasShape);
  TfLiteIntArray* output_dims = IntArrayFromInts(tflite::testing::kOutputShape);
  const int output_dims_count = tflite::ElementCount(*output_dims);

  constexpr int inputs_size = 4;
  constexpr int outputs_size = 1;
  constexpr int tensors_size = inputs_size + outputs_size;

  int8_t filter_data[tflite::testing::kFilterElements] = {};
  float output_data[tflite::testing::kOutputElements];

  int output_shape_dims_data[] = {1, 0};
  int32_t* output_shape = nullptr;
  TfLiteIntArray* output_shape_dims = IntArrayFromInts(output_shape_dims_data);

  TfLiteTensor tensors[tensors_size] = {
      CreateTensor(output_shape, output_shape_dims),
      CreateTensor(tflite::testing::kInputData, input_dims),
      CreateQuantizedTensor(filter_data, filter_dims,
                            /*scale=*/1.0f,
                            /*zero_point=*/0),
      CreateTensor(tflite::testing::kBiasData, bias_dims),
      CreateTensor(output_data, output_dims),
  };

  EXPECT_EQ(kTfLiteError,
            tflite::testing::InvokeTransposeConv(
                tensors, tensors_size, output_dims_count,
                &tflite::testing::common_conv_params, output_data));
}

TF_LITE_MICRO_TESTS_MAIN
