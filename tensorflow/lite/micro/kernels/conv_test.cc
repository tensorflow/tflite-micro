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

#include "tensorflow/lite/micro/kernels/conv_test.h"

#include <cmath>
#include <cstring>
#include <type_traits>

#include "tensorflow/lite/micro/builtin_op_data.h"
#include "tensorflow/lite/micro/kernels/internal/reference/conv.h"
#include "tensorflow/lite/micro/kernels/internal/types.h"
#include "tensorflow/lite/micro/kernels/kernel_runner.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/padding.h"
#include "tensorflow/lite/micro/kernels/testdata/conv_test_data.h"
#include "tensorflow/lite/micro/micro_arena_constants.h"
#include "tensorflow/lite/micro/micro_common.h"
#include "tensorflow/lite/micro/micro_log.h"
#include "tensorflow/lite/micro/micro_utils.h"
#include "tensorflow/lite/micro/test_helpers.h"
#include "tensorflow/lite/micro/testing/micro_test_v2.h"

namespace tflite {
namespace testing {
namespace {
// Common inputs and outputs.
constexpr int kInputElements = 16;
static int kInputShape[] = {4, 2, 2, 4, 1};
static const float kInputData[kInputElements] = {1, 1, 1, 1, 2, 2, 2, 2,
                                                 1, 2, 3, 4, 1, 2, 3, 4};

constexpr int kFilterElements = 12;
static int kFilterShape[] = {4, 3, 2, 2, 1};
static const float kFilterData[kFilterElements] = {1,  2, 3,  4,  -1, 1,
                                                   -1, 1, -1, -1, 1,  1};

constexpr int kBiasElements = 3;
static int kBiasShape[] = {1, 3};
static const float kBiasData[kBiasElements] = {1, 2, 3};

constexpr int kOutputElements = 12;
static int kOutputShape[] = {4, 2, 1, 2, 3};
static const float kGoldenData[kOutputElements] = {18, 2, 5, 18, 2, 5,
                                                   17, 4, 3, 37, 4, 3};

static TfLiteConvParams common_conv_params = {
    kTfLitePaddingValid,  // padding
    2,                    // stride_width
    2,                    // stride_height
    kTfLiteActNone,       // activation
    1,                    // dilation_width_factor
    1,                    // dilation_height_factor
    kTfLiteNoType         // quantized_bias_type
};

// Fills `data` with multiples of 0.25 in [-1, 1]. Products and sums of these
// values are exact in float32, so the result does not depend on the order in
// which a kernel accumulates them.
void FillConvTestPattern(float* data, int size, int seed) {
  for (int i = 0; i < size; ++i) {
    data[i] = static_cast<float>((i * 7 + seed) % 9 - 4) * 0.25f;
  }
}

// Fills `data` with values k / 7 in [-11/7, 11/7]. These are not exactly
// representable, so the result depends on the accumulation order.
void FillConvTestPatternInexact(float* data, int size, int seed) {
  for (int i = 0; i < size; ++i) {
    data[i] = static_cast<float>((i * 13 + seed) % 23 - 11) / 7.0f;
  }
}

// Runs a float convolution whose input, filter and bias are generated with
// FillConvTestPattern (or FillConvTestPatternInexact when `inexact_data` is
// true) using seeds 1, 2 and 3, and compares against `golden`. When
// `bias_shape` is nullptr the node is run without a bias tensor.
void TestConvFloatPattern(int* input_shape, float* input_data,
                          int* filter_shape, float* filter_data,
                          int* bias_shape, float* bias_data, int* output_shape,
                          const float* golden, float* output_data,
                          TfLiteConvParams* conv_params,
                          bool inexact_data = false) {
  void (*fill)(float*, int, int) =
      inexact_data ? FillConvTestPatternInexact : FillConvTestPattern;
  TfLiteIntArray* input_dims = IntArrayFromInts(input_shape);
  TfLiteIntArray* filter_dims = IntArrayFromInts(filter_shape);
  TfLiteIntArray* output_dims = IntArrayFromInts(output_shape);
  const int output_count = ElementCount(*output_dims);
  fill(input_data, ElementCount(*input_dims), 1);
  fill(filter_data, ElementCount(*filter_dims), 2);

  constexpr int kMaxTensors = 4;
  TfLiteTensor tensors[kMaxTensors];
  int tensors_size = 0;
  tensors[tensors_size++] = CreateTensor(input_data, input_dims);
  tensors[tensors_size++] = CreateTensor(filter_data, filter_dims);
  if (bias_shape != nullptr) {
    TfLiteIntArray* bias_dims = IntArrayFromInts(bias_shape);
    fill(bias_data, ElementCount(*bias_dims), 3);
    tensors[tensors_size++] = CreateTensor(bias_data, bias_dims);
  }
  tensors[tensors_size++] = CreateTensor(output_data, output_dims);

  int inputs_with_bias[] = {3, 0, 1, 2};
  int inputs_without_bias[] = {2, 0, 1};
  int* inputs_array_data =
      bias_shape != nullptr ? inputs_with_bias : inputs_without_bias;
  int outputs_array_data[] = {1, tensors_size - 1};
  micro::KernelRunner runner(Register_CONV_2D(), tensors, tensors_size,
                             IntArrayFromInts(inputs_array_data),
                             IntArrayFromInts(outputs_array_data), conv_params);
  ASSERT_EQ(runner.InitAndPrepare(reinterpret_cast<const char*>(conv_params)),
            kTfLiteOk);
  ASSERT_EQ(runner.Invoke(), kTfLiteOk);
  // Exact data must match exactly (up to the 1e-5 used elsewhere in this
  // file). Inexact data may differ by a few ULP depending on the accumulation
  // order, so a relative term is added.
  const float rel_tolerance = inexact_data ? 1e-5f : 0.0f;
  for (int i = 0; i < output_count; ++i) {
    EXPECT_NEAR(golden[i], output_data[i],
                1e-5f + rel_tolerance * std::fabs(golden[i]));
  }
}

// One differential test case. Shapes use TfLite's {rank, d0, d1, ...} form.
// The bias tensor, when present, has shape {1, output_channels} and is derived
// from `filter_shape`.
struct ConvFloatTestCase {
  const char* name;
  int input_shape[5];   // {4, batch, height, width, input_channels}
  int filter_shape[5];  // {4, output_channels, filter_h, filter_w, input_ch}
  int output_shape[5];  // {4, batch, out_h, out_w, output_channels}
  TfLiteConvParams params;
  bool has_bias;
  bool inexact_data;
};

// Scratch buffers are sized for the largest case in kConvFloatCases and shared
// across every case, so no per-case static arrays are needed.
constexpr int kConvDiffMaxInputElements = 784;   // 2*7*7*8 (3x3 stride2 relu6)
constexpr int kConvDiffMaxFilterElements = 576;  // 8*3*3*8 (3x3 stride2 relu6)
constexpr int kConvDiffMaxBiasElements = 9;      // patch-GEMM multi-tile
constexpr int kConvDiffMaxOutputElements = 378;  // 1*6*7*9 (patch-GEMM)

// The table mirrors the float coverage that was previously spread across the
// individual Float*ShouldMatchGolden tests. Each row names the kernel path and
// the original test it replaces.
const ConvFloatTestCase kConvFloatCases[] = {
    // 1x1 kernel, stride 1 (CMSIS-NN direct matmul path).  <- Float1x1Stride1
    {"Float1x1Stride1",
     {4, 1, 2, 4, 4},
     {4, 8, 1, 1, 4},
     {4, 1, 2, 4, 8},
     {kTfLitePaddingValid, 1, 1, kTfLiteActNone, 1, 1, kTfLiteNoType},
     true,
     false},
    // 1x1 kernel, stride 2 (CMSIS-NN 1x1 patch-GEMM path).  <- Float1x1Stride2
    {"Float1x1Stride2",
     {4, 1, 6, 8, 16},
     {4, 8, 1, 1, 16},
     {4, 1, 3, 4, 8},
     {kTfLitePaddingValid, 2, 2, kTfLiteActNone, 1, 1, kTfLiteNoType},
     true,
     false},
    // 1xN kernel, batch 2 (CMSIS-NN generic 1xN path).  <- Float1xNValid
    {"Float1xNValid",
     {4, 2, 1, 10, 4},
     {4, 8, 1, 4, 4},
     {4, 2, 1, 7, 8},
     {kTfLitePaddingValid, 1, 1, kTfLiteActNone, 1, 1, kTfLiteNoType},
     true,
     false},
    // 1xN, SAME padding, stride_w 2 (generic 1xN).  <- Float1xNSameStride2
    {"Float1xNSameStride2",
     {4, 1, 1, 10, 4},
     {4, 8, 1, 4, 4},
     {4, 1, 1, 5, 8},
     {kTfLitePaddingSame, 2, 1, kTfLiteActNone, 1, 1, kTfLiteNoType},
     true,
     false},
    // 1x3 kernel (CMSIS-NN specialized k3 path).  <- Float1x3
    {"Float1x3",
     {4, 1, 1, 8, 4},
     {4, 4, 1, 3, 4},
     {4, 1, 1, 6, 4},
     {kTfLitePaddingValid, 1, 1, kTfLiteActNone, 1, 1, kTfLiteNoType},
     true,
     false},
    // 3x3 kernel, SAME, Relu (CMSIS-NN patch-GEMM path).  <- Float3x3SameRelu
    {"Float3x3SameRelu",
     {4, 1, 5, 5, 4},
     {4, 8, 3, 3, 4},
     {4, 1, 5, 5, 8},
     {kTfLitePaddingSame, 1, 1, kTfLiteActRelu, 1, 1, kTfLiteNoType},
     true,
     false},
    // 3x3 kernel, stride 2, Relu6, batch 2.  <- Float3x3ValidStride2Relu6
    {"Float3x3ValidStride2Relu6",
     {4, 2, 7, 7, 8},
     {4, 8, 3, 3, 8},
     {4, 2, 3, 3, 8},
     {kTfLitePaddingValid, 2, 2, kTfLiteActRelu6, 1, 1, kTfLiteNoType},
     true,
     false},
    // 3x3 kernel, dilation 2 (CMSIS-NN patch-GEMM path).  <- Float3x3Dilation2
    {"Float3x3Dilation2",
     {4, 1, 7, 7, 2},
     {4, 8, 3, 3, 2},
     {4, 1, 3, 3, 8},
     {kTfLitePaddingValid, 1, 1, kTfLiteActNone, 2, 2, kTfLiteNoType},
     true,
     false},
    // 3x3 kernel, dilation 2, SAME, 4 out ch (direct loop path).
    // <- Float3x3Dilation2Direct
    {"Float3x3Dilation2Direct",
     {4, 1, 6, 6, 2},
     {4, 4, 3, 3, 2},
     {4, 1, 6, 6, 4},
     {kTfLitePaddingSame, 1, 1, kTfLiteActNone, 2, 2, kTfLiteNoType},
     true,
     false},
    // 3x3, SAME, inexact data spanning multiple patch-GEMM tiles with a
    // remainder; 9 out and 5 in channels (not multiples of 4).
    // <- FloatPatchGemmMultiTileInexact
    {"FloatPatchGemmMultiTileInexact",
     {4, 1, 6, 7, 5},
     {4, 9, 3, 3, 5},
     {4, 1, 6, 7, 9},
     {kTfLitePaddingSame, 1, 1, kTfLiteActNone, 1, 1, kTfLiteNoType},
     true,
     true},
    // 2x2 kernel, SAME asymmetric padding (patch-GEMM path).
    // <- Float2x2SameAsymmetricPadding
    {"Float2x2SameAsymmetricPadding",
     {4, 1, 5, 5, 4},
     {4, 8, 2, 2, 4},
     {4, 1, 5, 5, 8},
     {kTfLitePaddingSame, 1, 1, kTfLiteActNone, 1, 1, kTfLiteNoType},
     true,
     false},
    // 4x4 kernel, SAME, stride 2, asymmetric padding; 7 out, 5 in channels
    // (direct loop path).  <- Float4x4SameStride2AsymmetricPadding
    {"Float4x4SameStride2AsymmetricPadding",
     {4, 1, 7, 7, 5},
     {4, 7, 4, 4, 5},
     {4, 1, 4, 4, 7},
     {kTfLitePaddingSame, 2, 2, kTfLiteActNone, 1, 1, kTfLiteNoType},
     true,
     false},
    // 1x2 kernel, SAME asymmetric padding; 5 out, 3 in channels (generic 1xN).
    // <- Float1x2SameAsymmetricPadding
    {"Float1x2SameAsymmetricPadding",
     {4, 1, 1, 9, 3},
     {4, 5, 1, 2, 3},
     {4, 1, 1, 9, 5},
     {kTfLitePaddingSame, 1, 1, kTfLiteActNone, 1, 1, kTfLiteNoType},
     true,
     false},
    // 1x1 kernel, 3 out and 5 in channels (CMSIS-NN 1x1 path).
    // <- Float1x1OutChannels3
    {"Float1x1OutChannels3",
     {4, 1, 3, 5, 5},
     {4, 3, 1, 1, 5},
     {4, 1, 3, 5, 3},
     {kTfLitePaddingValid, 1, 1, kTfLiteActNone, 1, 1, kTfLiteNoType},
     true,
     false},
    // stride_h 2, stride_w 1, dilation_h 1, dilation_w 2 (patch-GEMM path).
    // <- FloatStrideH2W1DilationH1W2
    {"FloatStrideH2W1DilationH1W2",
     {4, 1, 7, 8, 4},
     {4, 8, 3, 3, 4},
     {4, 1, 3, 4, 8},
     {kTfLitePaddingValid, 1, 2, kTfLiteActNone, 2, 1, kTfLiteNoType},
     true,
     false},
    // stride_h 1, stride_w 2, dilation_h 2, dilation_w 1 (direct loop path).
    // <- FloatStrideH1W2DilationH2W1
    {"FloatStrideH1W2DilationH2W1",
     {4, 1, 7, 8, 2},
     {4, 4, 3, 3, 2},
     {4, 1, 3, 3, 4},
     {kTfLitePaddingValid, 2, 1, kTfLiteActNone, 1, 2, kTfLiteNoType},
     true,
     false},
#if defined(CMSIS_NN)
    // 3x3 kernel, SAME, without a bias tensor (CMSIS-NN patch-GEMM path).
    // Only built for CMSIS-NN: the Xtensa Vision P6 float kernel requires a
    // non-null bias and fails in prepare without one.  <- Float3x3NoBias
    {"Float3x3NoBias",
     {4, 1, 5, 5, 4},
     {4, 8, 3, 3, 4},
     {4, 1, 5, 5, 8},
     {kTfLitePaddingSame, 1, 1, kTfLiteActNone, 1, 1, kTfLiteNoType},
     false,
     false},
#endif  // defined(CMSIS_NN)
};

// Builds a RuntimeShape from a {rank, d0, d1, ...} array.
RuntimeShape RuntimeShapeFromInts(const int* shape) {
  RuntimeShape runtime_shape(shape[0]);
  for (int i = 0; i < shape[0]; ++i) {
    runtime_shape.SetDim(i, shape[i + 1]);
  }
  return runtime_shape;
}

// Runs one float convolution twice: once through Register_CONV_2D() (the kernel
// under test, which is CMSIS-NN in a CMSIS-NN build) and once through the
// portable reference_ops::Conv, then checks that the two outputs agree. Inputs,
// filter and bias use the same procedural pattern as TestConvFloatPattern
// (seeds 1, 2 and 3). This is a differential test: the expected values are
// computed, not hardcoded.
void TestConvFloatDifferential(const ConvFloatTestCase& tc, float* input_data,
                               float* filter_data, float* bias_data,
                               float* output_data, float* reference_data) {
  // IntArrayFromInts reinterprets the array as a TfLiteIntArray, so copy the
  // shapes out of the const table into mutable locals.
  int input_shape[5];
  int filter_shape[5];
  int output_shape[5];
  memcpy(input_shape, tc.input_shape, sizeof(input_shape));
  memcpy(filter_shape, tc.filter_shape, sizeof(filter_shape));
  memcpy(output_shape, tc.output_shape, sizeof(output_shape));
  int bias_shape[] = {1, tc.filter_shape[1]};

  TfLiteIntArray* input_dims = IntArrayFromInts(input_shape);
  TfLiteIntArray* filter_dims = IntArrayFromInts(filter_shape);
  TfLiteIntArray* output_dims = IntArrayFromInts(output_shape);
  const int input_count = ElementCount(*input_dims);
  const int filter_count = ElementCount(*filter_dims);
  const int output_count = ElementCount(*output_dims);
  const int bias_count = tc.filter_shape[1];
  ASSERT_LE(input_count, kConvDiffMaxInputElements);
  ASSERT_LE(filter_count, kConvDiffMaxFilterElements);
  ASSERT_LE(bias_count, kConvDiffMaxBiasElements);
  ASSERT_LE(output_count, kConvDiffMaxOutputElements);

  void (*fill)(float*, int, int) =
      tc.inexact_data ? FillConvTestPatternInexact : FillConvTestPattern;
  fill(input_data, input_count, 1);
  fill(filter_data, filter_count, 2);
  if (tc.has_bias) {
    fill(bias_data, bias_count, 3);
  }

  // Run the kernel under test through KernelRunner.
  TfLiteConvParams conv_params = tc.params;
  TfLiteTensor tensors[kConvMaxTensors];
  int tensors_size = 0;
  tensors[tensors_size++] = CreateTensor(input_data, input_dims);
  tensors[tensors_size++] = CreateTensor(filter_data, filter_dims);
  if (tc.has_bias) {
    tensors[tensors_size++] =
        CreateTensor(bias_data, IntArrayFromInts(bias_shape));
  }
  tensors[tensors_size++] = CreateTensor(output_data, output_dims);
  int inputs_with_bias[] = {3, 0, 1, 2};
  int inputs_without_bias[] = {2, 0, 1};
  int* inputs_array_data = tc.has_bias ? inputs_with_bias : inputs_without_bias;
  int outputs_array_data[] = {1, tensors_size - 1};
  micro::KernelRunner runner(Register_CONV_2D(), tensors, tensors_size,
                             IntArrayFromInts(inputs_array_data),
                             IntArrayFromInts(outputs_array_data),
                             &conv_params);
  ASSERT_EQ(runner.InitAndPrepare(reinterpret_cast<const char*>(&conv_params)),
            kTfLiteOk);
  ASSERT_EQ(runner.Invoke(), kTfLiteOk);

  // Compute the expected output with the portable reference kernel.
  int out_height = 0;
  int out_width = 0;
  micro::ConvParams op_params;
  const TfLitePaddingValues padding = micro::ComputePaddingHeightWidth(
      tc.params.stride_height, tc.params.stride_width,
      tc.params.dilation_height_factor, tc.params.dilation_width_factor,
      tc.input_shape[2], tc.input_shape[3], tc.filter_shape[2],
      tc.filter_shape[3], tc.params.padding, &out_height, &out_width);
  op_params.padding_values.height = padding.height;
  op_params.padding_values.width = padding.width;
  op_params.stride_height = tc.params.stride_height;
  op_params.stride_width = tc.params.stride_width;
  op_params.dilation_height_factor = tc.params.dilation_height_factor;
  op_params.dilation_width_factor = tc.params.dilation_width_factor;
  micro::CalculateActivationRange(tc.params.activation,
                                  &op_params.float_activation_min,
                                  &op_params.float_activation_max);

  const RuntimeShape input_rt = RuntimeShapeFromInts(input_shape);
  const RuntimeShape filter_rt = RuntimeShapeFromInts(filter_shape);
  const RuntimeShape output_rt = RuntimeShapeFromInts(output_shape);
  // Build the bias shape as a named local and pass it directly. Selecting it
  // with `tc.has_bias ? bias_rt : RuntimeShape()` would make the ternary a
  // prvalue and copy-construct a RuntimeShape; that copy is miscompiled by
  // arm-none-eabi-g++ at -O2 (the copy's dim becomes 0), so FlatSize() returns
  // 0 and the reference kernel's DCHECK on the bias shape aborts into an
  // infinite loop. When there is no bias the shape is empty and unused because
  // bias_data is null.
  RuntimeShape bias_rt(tc.has_bias ? 1 : 0);
  if (tc.has_bias) {
    bias_rt.SetDim(0, bias_count);
  }
  const RuntimeShape im2col_rt;
  micro::reference_ops::Conv(op_params, input_rt, input_data, filter_rt,
                             filter_data, bias_rt,
                             tc.has_bias ? bias_data : nullptr, output_rt,
                             reference_data, im2col_rt, nullptr);

  // Exact patterns must match to 1e-5; inexact patterns may differ by a few
  // ULP depending on accumulation order, so a small relative term is added.
  const float rel_tolerance = tc.inexact_data ? 1e-5f : 0.0f;
  for (int i = 0; i < output_count; ++i) {
    EXPECT_NEAR(reference_data[i], output_data[i],
                1e-5f + rel_tolerance * std::fabs(reference_data[i]));
  }
}

}  // namespace
}  // namespace testing
}  // namespace tflite

// This test covers the CMSIS-NN float32 CONV_2D dispatch and is only built for
// CMSIS-NN. Other ports (notably Xtensa Vision P6) require a non-null bias and
// fail in prepare when the optional bias tensor is omitted.
#if defined(CMSIS_NN)
TEST(ConvTest, OptionalBiasShouldPrepareAndInvoke) {
  using tflite::testing::CreateTensor;
  using tflite::testing::IntArrayFromInts;
  int input_shape[] = {4, 1, 2, 2, 1};
  int filter_shape[] = {4, 1, 1, 1, 1};
  int output_shape[] = {4, 1, 2, 2, 1};
  float input_data[] = {1, 2, 3, 4};
  float filter_data[] = {2};
  float output_data[] = {0, 0, 0, 0};
  TfLiteTensor tensors[] = {
      CreateTensor(input_data, IntArrayFromInts(input_shape)),
      CreateTensor(filter_data, IntArrayFromInts(filter_shape)),
      {},
      CreateTensor(output_data, IntArrayFromInts(output_shape)),
  };
  int inputs_data[] = {3, 0, 1, kTfLiteOptionalTensor};
  int outputs_data[] = {1, 3};
  TfLiteConvParams params = {kTfLitePaddingValid, 1, 1, kTfLiteActNone, 1, 1,
                             kTfLiteNoType};
  tflite::micro::KernelRunner runner(tflite::Register_CONV_2D(), tensors, 4,
                                     IntArrayFromInts(inputs_data),
                                     IntArrayFromInts(outputs_data), &params);

  ASSERT_EQ(runner.InitAndPrepare(reinterpret_cast<const char*>(&params)),
            kTfLiteOk);
  ASSERT_EQ(runner.Invoke(), kTfLiteOk);
  const float expected[] = {2, 4, 6, 8};
  for (int i = 0; i < 4; ++i) {
    EXPECT_EQ(output_data[i], expected[i]);
  }
}
#endif  // defined(CMSIS_NN)

TEST(ConvTest, SimpleTestQuantized4bitPerChannel) {
  const int output_dims_count = 12;
  int8_t output_data[output_dims_count];

  const float input_scale = 0.5f;
  const float output_scale = 1.0f;
  const int input_zero_point = 0;
  const int output_zero_point = 0;

  int8_t input_quantized[tflite::testing::kInputElements];
  int8_t filter_quantized[tflite::testing::kFilterElements];
  int32_t bias_quantized[tflite::testing::kBiasElements];
  int8_t golden_quantized[tflite::testing::kOutputElements];
  int zero_points[tflite::testing::kBiasElements + 1];
  float scales[tflite::testing::kBiasElements + 1];

  tflite::testing::TestConvQuantizedPerChannel(
      tflite::testing::kInputShape, tflite::testing::kInputData,
      input_quantized, input_scale, input_zero_point,
      tflite::testing::kFilterShape, tflite::testing::kFilterData,
      filter_quantized, tflite::testing::kBiasShape, tflite::testing::kBiasData,
      bias_quantized, scales, zero_points, tflite::testing::kOutputShape,
      tflite::testing::kGoldenData, golden_quantized, output_scale,
      output_zero_point, &tflite::testing::common_conv_params,
      tflite::Register_CONV_2D(), output_data, kTfLiteInt4);
}

TEST(ConvTest, SimpleTestQuantizedPerChannel) {
  const int output_dims_count = 12;
  int8_t output_data[output_dims_count];

  const float input_scale = 0.5f;
  const float output_scale = 1.0f;
  const int input_zero_point = 0;
  const int output_zero_point = 0;

  int8_t input_quantized[tflite::testing::kInputElements];
  int8_t filter_quantized[tflite::testing::kFilterElements];
  int32_t bias_quantized[tflite::testing::kBiasElements];
  int8_t golden_quantized[tflite::testing::kOutputElements];
  int zero_points[tflite::testing::kBiasElements + 1];
  float scales[tflite::testing::kBiasElements + 1];

  tflite::testing::TestConvQuantizedPerChannel(
      tflite::testing::kInputShape, tflite::testing::kInputData,
      input_quantized, input_scale, input_zero_point,
      tflite::testing::kFilterShape, tflite::testing::kFilterData,
      filter_quantized, tflite::testing::kBiasShape, tflite::testing::kBiasData,
      bias_quantized, scales, zero_points, tflite::testing::kOutputShape,
      tflite::testing::kGoldenData, golden_quantized, output_scale,
      output_zero_point, &tflite::testing::common_conv_params,
      tflite::Register_CONV_2D(), output_data);
}

TEST(ConvTest, SimpleTestFloat) {
  float output_data[tflite::testing::kOutputElements];

  tflite::testing::TestConvFloat(
      tflite::testing::kInputShape, tflite::testing::kInputData,
      tflite::testing::kFilterShape, tflite::testing::kFilterData,
      tflite::testing::kBiasShape, tflite::testing::kBiasData,
      tflite::testing::kOutputShape, tflite::testing::kGoldenData,
      &tflite::testing::common_conv_params, tflite::Register_CONV_2D(),
      output_data);
}

TEST(ConvTest, InputAndFilterSameWidthHeight) {
  const int output_dims_count = 2;
  float output_data[output_dims_count];

  int kFilterShape[] = {4, 1, 2, 4, 1};
  const float filter_values[] = {1, 2, 3, 4, -1, -1, 1, 1};
  int kBiasShape[] = {1, 1};
  const float bias_values[] = {0};
  int kOutputShape[] = {4, 2, 1, 1, 1};
  const float expected_output[] = {10, 34};

  tflite::testing::TestConvFloat(
      tflite::testing::kInputShape, tflite::testing::kInputData, kFilterShape,
      filter_values, kBiasShape, bias_values, kOutputShape, expected_output,
      &tflite::testing::common_conv_params, tflite::Register_CONV_2D(),
      output_data);
}

TEST(ConvTest, InputOutputDifferentTypeIsError) {
  using tflite::testing::CreateQuantizedTensor;
  using tflite::testing::CreateTensor;
  using tflite::testing::IntArrayFromInts;

  TfLiteIntArray* input_dims = IntArrayFromInts(tflite::testing::kInputShape);
  TfLiteIntArray* filter_dims = IntArrayFromInts(tflite::testing::kFilterShape);
  TfLiteIntArray* bias_dims = IntArrayFromInts(tflite::testing::kBiasShape);
  TfLiteIntArray* output_dims = IntArrayFromInts(tflite::testing::kOutputShape);
  const int output_dims_count = tflite::ElementCount(*output_dims);
  constexpr int inputs_size = 3;
  constexpr int outputs_size = 1;
  constexpr int tensors_size = inputs_size + outputs_size;

  int8_t output_data[tflite::testing::kOutputElements];
  TfLiteTensor tensors[tensors_size] = {
      CreateTensor(tflite::testing::kInputData, input_dims),
      CreateTensor(tflite::testing::kFilterData, filter_dims),
      CreateTensor(tflite::testing::kBiasData, bias_dims),
      CreateQuantizedTensor(output_data, output_dims, /*scale=*/0.0f,
                            /*zero_point=*/0),
  };
  EXPECT_EQ(kTfLiteError, tflite::testing::InvokeConv(
                              tensors, tensors_size, output_dims_count,
                              &tflite::testing::common_conv_params,
                              tflite::Register_CONV_2D(), output_data));
}

TEST(ConvTest, HybridModeIsError) {
  using tflite::testing::CreateQuantizedTensor;
  using tflite::testing::CreateTensor;
  using tflite::testing::IntArrayFromInts;

  TfLiteIntArray* input_dims = IntArrayFromInts(tflite::testing::kInputShape);
  TfLiteIntArray* filter_dims = IntArrayFromInts(tflite::testing::kFilterShape);
  TfLiteIntArray* bias_dims = IntArrayFromInts(tflite::testing::kBiasShape);
  TfLiteIntArray* output_dims = IntArrayFromInts(tflite::testing::kOutputShape);
  const int output_dims_count = tflite::ElementCount(*output_dims);
  constexpr int inputs_size = 3;
  constexpr int outputs_size = 1;
  constexpr int tensors_size = inputs_size + outputs_size;

  int8_t filter_data[tflite::testing::kFilterElements] = {};
  float output_data[tflite::testing::kOutputElements];
  TfLiteTensor tensors[tensors_size] = {
      CreateTensor(tflite::testing::kInputData, input_dims),
      CreateQuantizedTensor(filter_data, filter_dims,
                            /*scale=*/0.0f,
                            /*zero_point=*/0),
      CreateTensor(tflite::testing::kBiasData, bias_dims),
      CreateTensor(output_data, output_dims),
  };
  EXPECT_EQ(kTfLiteError, tflite::testing::InvokeConv(
                              tensors, tensors_size, output_dims_count,
                              &tflite::testing::common_conv_params,
                              tflite::Register_CONV_2D(), output_data));
}

TEST(ConvTest, SimpleTestQuantized16x8PerChannel64bBias) {
  const int output_dims_count = 12;
  int16_t output_data[output_dims_count];

  const float input_scale = 0.5f;
  const float output_scale = 1.0f;
  const int input_zero_point = 0;
  const int output_zero_point = 0;

  int16_t input_quantized[tflite::testing::kInputElements];
  int8_t filter_quantized[tflite::testing::kFilterElements];
  std::int64_t bias_quantized[tflite::testing::kBiasElements];
  int16_t golden_quantized[tflite::testing::kOutputElements];
  int zero_points[tflite::testing::kBiasElements + 1];
  float scales[tflite::testing::kBiasElements + 1];

  tflite::testing::TestConvQuantizedPerChannel(
      tflite::testing::kInputShape, tflite::testing::kInputData,
      input_quantized, input_scale, input_zero_point,
      tflite::testing::kFilterShape, tflite::testing::kFilterData,
      filter_quantized, tflite::testing::kBiasShape, tflite::testing::kBiasData,
      bias_quantized, scales, zero_points, tflite::testing::kOutputShape,
      tflite::testing::kGoldenData, golden_quantized, output_scale,
      output_zero_point, &tflite::testing::common_conv_params,
      tflite::Register_CONV_2D(), output_data);
}

TEST(ConvTest, SimpleTestQuantized16x8PerChannel32bBias) {
  const int output_dims_count = 12;
  int16_t output_data[output_dims_count];

  const float input_scale = 0.5f;
  const float output_scale = 1.0f;
  const int input_zero_point = 0;
  const int output_zero_point = 0;

  int16_t input_quantized[tflite::testing::kInputElements];
  int8_t filter_quantized[tflite::testing::kFilterElements];
  int32_t bias_quantized[tflite::testing::kBiasElements];
  int16_t golden_quantized[tflite::testing::kOutputElements];
  int zero_points[tflite::testing::kBiasElements + 1];
  float scales[tflite::testing::kBiasElements + 1];

  tflite::testing::TestConvQuantizedPerChannel(
      tflite::testing::kInputShape, tflite::testing::kInputData,
      input_quantized, input_scale, input_zero_point,
      tflite::testing::kFilterShape, tflite::testing::kFilterData,
      filter_quantized, tflite::testing::kBiasShape, tflite::testing::kBiasData,
      bias_quantized, scales, zero_points, tflite::testing::kOutputShape,
      tflite::testing::kGoldenData, golden_quantized, output_scale,
      output_zero_point, &tflite::testing::common_conv_params,
      tflite::Register_CONV_2D(), output_data);
}

TEST(ConvTest, SimpleTestDilatedQuantizedPerChannel) {
  const int output_dims_count = 24;
  int8_t output_data[output_dims_count];

  const float input_scale = 0.5f;
  const float output_scale = 1.0f;
  const int input_zero_point = 0;
  const int output_zero_point = 0;

  const int input_elements = 48;
  int input_shape[] = {4, 2, 4, 6, 1};
  const float input_data[] = {
      // b = 0
      1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4,
      // b = 1
      1, 2, 3, 4, 5, 6, 2, 6, 2, 4, 4, 2, 3, 2, 6, 5, 1, 4, 1, 2, 1, 4, 6, 3};
  const int output_elements = 24;
  int output_shape[] = {4, 2, 2, 2, 3};
  const float golden_data[] = {25, 2, 7, 25, 2, 7, 10, 2, -3, 10, 2, -3,
                               39, 7, 6, 50, 3, 4, 14, 4, -5, 15, 0, -7};

  int8_t input_quantized[input_elements];
  int8_t filter_quantized[tflite::testing::kFilterElements];
  int32_t bias_quantized[tflite::testing::kBiasElements];
  int8_t golden_quantized[output_elements];
  int zero_points[tflite::testing::kBiasElements + 1];
  float scales[tflite::testing::kBiasElements + 1];

  TfLiteConvParams conv_params{tflite::testing::common_conv_params};
  conv_params.dilation_width_factor = 3;
  conv_params.dilation_height_factor = 2;

  tflite::testing::TestConvQuantizedPerChannel(
      input_shape, input_data, input_quantized, input_scale, input_zero_point,
      tflite::testing::kFilterShape, tflite::testing::kFilterData,
      filter_quantized, tflite::testing::kBiasShape, tflite::testing::kBiasData,
      bias_quantized, scales, zero_points, output_shape, golden_data,
      golden_quantized, output_scale, output_zero_point, &conv_params,
      tflite::Register_CONV_2D(), output_data);
}

TEST(ConvTest, SimpleTestQuantizedPerChannelRelu6) {
  const int output_dims_count = 12;
  int8_t output_data[output_dims_count];

  const float bias_values[] = {1, 2, -3};
  const float golden_data[] = {6, 2, 0, 6, 2, 0, 6, 4, 0, 6, 4, 0};

  const float input_scale = 0.023529f;
  const float output_scale = 0.023529f;
  const int input_zero_point = -128;
  const int output_zero_point = -128;

  int8_t input_quantized[tflite::testing::kInputElements];
  int8_t filter_quantized[tflite::testing::kFilterElements];
  int32_t bias_quantized[tflite::testing::kBiasElements];
  int8_t golden_quantized[tflite::testing::kOutputElements];
  int zero_points[tflite::testing::kBiasElements + 1];
  float scales[tflite::testing::kBiasElements + 1];

  tflite::testing::TestConvQuantizedPerChannel(
      tflite::testing::kInputShape, tflite::testing::kInputData,
      input_quantized, input_scale, input_zero_point,
      tflite::testing::kFilterShape, tflite::testing::kFilterData,
      filter_quantized, tflite::testing::kBiasShape, bias_values,
      bias_quantized, scales, zero_points, tflite::testing::kOutputShape,
      golden_data, golden_quantized, output_scale, output_zero_point,
      &tflite::testing::common_conv_params, tflite::Register_CONV_2D(),
      output_data);
}

TEST(ConvTest, SimpleTestQuantized16x8PerChannelRelu664bBias) {
  const int output_dims_count = 12;
  int16_t output_data[output_dims_count];

  const float bias_values[] = {1, 2, -3};
  const float golden_data[] = {6, 2, 0, 6, 2, 0, 6, 4, 0, 6, 4, 0};

  const float input_scale = 0.023529f;
  const float output_scale = 0.023529f;
  const int input_zero_point = 0;
  const int output_zero_point = 0;

  int16_t input_quantized[tflite::testing::kInputElements];
  int8_t filter_quantized[tflite::testing::kFilterElements];
  std::int64_t bias_quantized[tflite::testing::kBiasElements];
  int16_t golden_quantized[tflite::testing::kOutputElements];
  int zero_points[tflite::testing::kBiasElements + 1];
  float scales[tflite::testing::kBiasElements + 1];

  TfLiteConvParams conv_params{tflite::testing::common_conv_params};
  conv_params.activation = kTfLiteActRelu6;
  tflite::testing::TestConvQuantizedPerChannel(
      tflite::testing::kInputShape, tflite::testing::kInputData,
      input_quantized, input_scale, input_zero_point,
      tflite::testing::kFilterShape, tflite::testing::kFilterData,
      filter_quantized, tflite::testing::kBiasShape, bias_values,
      bias_quantized, scales, zero_points, tflite::testing::kOutputShape,
      golden_data, golden_quantized, output_scale, output_zero_point,
      &conv_params, tflite::Register_CONV_2D(), output_data);
}

TEST(ConvTest, SimpleTestQuantized16x8PerChannelRelu632bBias) {
  const int output_dims_count = 12;
  int16_t output_data[output_dims_count];

  const float bias_values[] = {1, 2, -3};
  const float golden_data[] = {6, 2, 0, 6, 2, 0, 6, 4, 0, 6, 4, 0};

  const float input_scale = 0.023529f;
  const float output_scale = 0.023529f;
  const int input_zero_point = 0;
  const int output_zero_point = 0;

  int16_t input_quantized[tflite::testing::kInputElements];
  int8_t filter_quantized[tflite::testing::kFilterElements];
  int32_t bias_quantized[tflite::testing::kBiasElements];
  int16_t golden_quantized[tflite::testing::kOutputElements];
  int zero_points[tflite::testing::kBiasElements + 1];
  float scales[tflite::testing::kBiasElements + 1];

  TfLiteConvParams conv_params{tflite::testing::common_conv_params};
  conv_params.activation = kTfLiteActRelu6;
  tflite::testing::TestConvQuantizedPerChannel(
      tflite::testing::kInputShape, tflite::testing::kInputData,
      input_quantized, input_scale, input_zero_point,
      tflite::testing::kFilterShape, tflite::testing::kFilterData,
      filter_quantized, tflite::testing::kBiasShape, bias_values,
      bias_quantized, scales, zero_points, tflite::testing::kOutputShape,
      golden_data, golden_quantized, output_scale, output_zero_point,
      &conv_params, tflite::Register_CONV_2D(), output_data);
}

TEST(ConvTest, Kernel1x1QuantizedPerChannel) {
  // conv params:
  // padding, stride_<width,height>, activation, dilation_<width, height>
  TfLiteConvParams conv_params = {
      kTfLitePaddingValid, 1, 1, kTfLiteActNone, 1, 1, kTfLiteNoType};

  int input_shape[] = {4, 1, 2, 2, 4};  // [len,N,H,W,C]
  constexpr int input_elements =
      1 * 2 * 2 *
      4;  // input_shape[1] * input_shape[2] * input_shape[3] * input_shape[4];
  constexpr float input_data[input_elements] = {1, 1, 1, 1, 2, 2, 2, 2,
                                                1, 2, 3, 4, 1, 2, 3, 4};

  int filter_shape[] = {4, 3, 1, 1, 4};
  constexpr int filter_elements =
      3 * 1 * 1 * 4;  //      filter_shape[1] * filter_shape[2] *
                      //      filter_shape[3] * filter_shape[4];
  const float filter_data[filter_elements] = {1,  2, 3,  4,  -1, 1,
                                              -1, 1, -1, -1, 1,  1};

  constexpr int bias_elements = 3;  // filter_shape[1];
  int bias_shape[] = {1, bias_elements};
  constexpr float bias_data[bias_elements] = {1, 2, 3};

  int output_shape[] = {4, 1, 2, 2, bias_elements};
  constexpr int output_elements = 4 * 3;
  int8_t output_data[output_elements];

  const float golden_data[output_elements] = {11, 2, 3, 21, 2, 3,
                                              31, 4, 7, 31, 4, 7};

  const float input_scale = 0.5f;
  const float output_scale = 1.0f;
  const int input_zero_point = 0;
  const int output_zero_point = 0;

  int8_t input_quantized[input_elements];
  int8_t filter_quantized[filter_elements];
  int32_t bias_quantized[bias_elements];
  int8_t golden_quantized[output_elements];
  int zero_points[bias_elements + 1];
  float scales[bias_elements + 1];

  tflite::testing::TestConvQuantizedPerChannel(
      input_shape, input_data, input_quantized, input_scale, input_zero_point,
      filter_shape, filter_data, filter_quantized, bias_shape, bias_data,
      bias_quantized, scales, zero_points, output_shape, golden_data,
      golden_quantized, output_scale, output_zero_point, &conv_params,
      tflite::Register_CONV_2D(), output_data);
}

TEST(ConvTest, Kernel1x1QuantizedPerChannelRelu6) {
  // conv params:
  // padding, stride_<width,height>, activation, dilation_<width, height>
  TfLiteConvParams conv_params = {
      kTfLitePaddingValid, 1, 1, kTfLiteActRelu6, 1, 1, kTfLiteNoType};

  int input_shape[] = {4, 1, 2, 2, 4};  // [len,N,H,W,C]
  constexpr int input_elements =
      1 * 2 * 2 *
      4;  // input_shape[1] * input_shape[2] * input_shape[3] * input_shape[4];
  constexpr float input_data[input_elements] = {1, 1, 1, 1, 2, 2, 2, 2,
                                                1, 2, 3, 4, 1, 2, 3, 4};

  int filter_shape[] = {4, 3, 1, 1, 4};
  constexpr int filter_elements =
      3 * 1 * 1 * 4;  //      filter_shape[1] * filter_shape[2] *
                      //      filter_shape[3] * filter_shape[4];
  const float filter_data[filter_elements] = {1,  2, 3,  4,  -1, 1,
                                              -1, 1, -1, -1, 1,  1};

  constexpr int bias_elements = 3;  // filter_shape[1];
  int bias_shape[] = {1, bias_elements};
  constexpr float bias_data[bias_elements] = {1, 2, -3};

  int output_shape[] = {4, 1, 2, 2, bias_elements};
  constexpr int output_elements = 4 * 3;
  int8_t output_data[output_elements];

  const float golden_data[output_elements] = {6, 2, 0, 6, 2, 0,
                                              6, 4, 1, 6, 4, 1};

  const float input_scale = 0.023529f;
  const float output_scale = 0.023529f;
  const int input_zero_point = -128;
  const int output_zero_point = -128;

  int8_t input_quantized[input_elements];
  int8_t filter_quantized[filter_elements];
  int32_t bias_quantized[bias_elements];
  int8_t golden_quantized[output_elements];
  int zero_points[bias_elements + 1];
  float scales[bias_elements + 1];

  tflite::testing::TestConvQuantizedPerChannel(
      input_shape, input_data, input_quantized, input_scale, input_zero_point,
      filter_shape, filter_data, filter_quantized, bias_shape, bias_data,
      bias_quantized, scales, zero_points, output_shape, golden_data,
      golden_quantized, output_scale, output_zero_point, &conv_params,
      tflite::Register_CONV_2D(), output_data);
}

TEST(ConvTest, Kernel1x1Quantized16x8PerChannelRelu6) {
  // conv params:
  // padding, stride_<width,height>, activation, dilation_<width, height>
  TfLiteConvParams conv_params = {
      kTfLitePaddingValid, 1, 1, kTfLiteActRelu6, 1, 1, kTfLiteNoType};

  int input_shape[] = {4, 1, 2, 2, 4};  // [len,N,H,W,C]
  const int input_elements = 1 * 2 * 2 * 4;
  const float input_data[input_elements] = {1, 1, 1, 1, 2, 2, 2, 2,
                                            1, 2, 3, 4, 1, 2, 3, 4};

  int filter_shape[] = {4, 3, 1, 1, 4};
  const int filter_elements = 3 * 1 * 1 * 4;
  const float filter_data[filter_elements] = {1,  2, 3,  4,  -1, 1,
                                              -1, 1, -1, -1, 1,  1};

  const int bias_elements = 3;
  int bias_shape[] = {1, bias_elements};
  const float bias_data[bias_elements] = {1, 2, -3};

  int output_shape[] = {4, 1, 2, 2, bias_elements};
  const int output_elements = 4 * 3;
  int16_t output_data[output_elements];

  const float golden_data[output_elements] = {6, 2, 0, 6, 2, 0,
                                              6, 4, 1, 6, 4, 1};

  const float input_scale = 0.023529f;
  const float output_scale = 0.023529f;
  const int input_zero_point = 0;
  const int output_zero_point = 0;

  int16_t input_quantized[input_elements];
  int8_t filter_quantized[filter_elements];
  std::int64_t bias_quantized[bias_elements];
  int16_t golden_quantized[output_elements];
  int zero_points[bias_elements + 1];
  float scales[bias_elements + 1];

  tflite::testing::TestConvQuantizedPerChannel(
      input_shape, input_data, input_quantized, input_scale, input_zero_point,
      filter_shape, filter_data, filter_quantized, bias_shape, bias_data,
      bias_quantized, scales, zero_points, output_shape, golden_data,
      golden_quantized, output_scale, output_zero_point, &conv_params,
      tflite::Register_CONV_2D(), output_data);
}

TEST(ConvTest, BroadcastPerLayerQuantizationToPerChannelShouldMatchGolden) {
  const int output_dims_count = 12;
  int8_t output_data[output_dims_count];

  const float input_scale = 1.0f;
  const float filter_scale = 1.0f;
  const float output_scale = 1.0f;

  int8_t input_quantized[tflite::testing::kInputElements];
  int8_t filter_quantized[tflite::testing::kFilterElements];
  int32_t bias_quantized[tflite::testing::kBiasElements];
  int8_t golden_quantized[tflite::testing::kOutputElements];

  TfLiteIntArray* input_dims =
      tflite::testing::IntArrayFromInts(tflite::testing::kInputShape);
  TfLiteIntArray* filter_dims =
      tflite::testing::IntArrayFromInts(tflite::testing::kFilterShape);
  TfLiteIntArray* bias_dims =
      tflite::testing::IntArrayFromInts(tflite::testing::kBiasShape);
  TfLiteIntArray* output_dims =
      tflite::testing::IntArrayFromInts(tflite::testing::kOutputShape);

  // Create per-layer quantized int8_t input tensor.
  TfLiteTensor input_tensor = tflite::testing::CreateQuantizedTensor(
      tflite::testing::kInputData, input_quantized, input_dims, input_scale, 0);
  int input_zero_points[2] = {1, 0};
  float input_scales[2] = {1, input_scale};
  TfLiteAffineQuantization input_quant = {
      tflite::testing::FloatArrayFromFloats(input_scales),
      tflite::testing::IntArrayFromInts(input_zero_points), 0};
  input_tensor.quantization = {kTfLiteAffineQuantization, &input_quant};

  // Create per-layer quantized int8_t filter tensor.
  TfLiteTensor filter_tensor = tflite::testing::CreateQuantizedTensor(
      tflite::testing::kFilterData, filter_quantized, filter_dims, filter_scale,
      0);
  int filter_zero_points[2] = {1, 0};
  float filter_scales[2] = {1, filter_scale};
  TfLiteAffineQuantization filter_quant = {
      tflite::testing::FloatArrayFromFloats(filter_scales),
      tflite::testing::IntArrayFromInts(filter_zero_points), 0};
  filter_tensor.quantization = {kTfLiteAffineQuantization, &filter_quant};

  // Create per-layer quantized int32_t bias tensor.
  tflite::SymmetricQuantize(tflite::testing::kBiasData, bias_quantized,
                            tflite::testing::kBiasElements,
                            input_scale * output_scale);
  TfLiteTensor bias_tensor =
      tflite::testing::CreateTensor(bias_quantized, bias_dims);

  int bias_zero_points[2] = {1, 0};
  float bias_scales[2] = {1, input_scale * filter_scale};
  TfLiteAffineQuantization bias_quant = {
      tflite::testing::FloatArrayFromFloats(bias_scales),
      tflite::testing::IntArrayFromInts(bias_zero_points), 0};
  bias_tensor.quantization = {kTfLiteAffineQuantization, &bias_quant};

  // Create per-layer quantized int8_t output tensor.
  TfLiteTensor output_tensor = tflite::testing::CreateQuantizedTensor(
      output_data, output_dims, output_scale, 0 /* quantized dimension */);
  int output_zero_points[2] = {1, 0};
  float output_scales[2] = {1, output_scale};
  TfLiteAffineQuantization output_quant = {
      tflite::testing::FloatArrayFromFloats(output_scales),
      tflite::testing::IntArrayFromInts(output_zero_points), 0};
  output_tensor.quantization = {kTfLiteAffineQuantization, &output_quant};

  constexpr int inputs_size = 3;
  constexpr int outputs_size = 1;
  constexpr int tensors_size = inputs_size + outputs_size;
  TfLiteTensor tensors[tensors_size] = {
      input_tensor,
      filter_tensor,
      bias_tensor,
      output_tensor,
  };

  tflite::Quantize(tflite::testing::kGoldenData, golden_quantized,
                   output_dims_count, output_scale, 0);

  tflite::testing::ValidateConvGoldens(tensors, tensors_size, golden_quantized,
                                       output_dims_count,
                                       &tflite::testing::common_conv_params,
                                       tflite::Register_CONV_2D(), output_data);
}

TEST(ConvTest, Int8Filter1x3x3x1ShouldMatchGoldenEvenInputPaddingSame) {
  using tflite::ElementCount;
  using tflite::kConvFilter1x3x3x1;
  using tflite::kConvGoldenOutput4x4InputPaddingSame2x2;
  using tflite::kConvInput1x4x4x1;
  using tflite::kConvZeroBias;
  using tflite::testing::CreateTensor;
  using tflite::testing::FloatArrayFromFloats;
  using tflite::testing::IntArrayFromInts;
  using tflite::testing::ValidateConvGoldens;

  constexpr int kInDepth = 1;
  constexpr int kOutDepth = 1;

  // Input quantization parameters: same scale and zero point for all input
  // elements.
  constexpr float kInputScale = 0.00392120517f;
  constexpr int kInputZeroPoint = -128;
  float input_scales[] = {1, kInputScale};
  int input_zero_points[] = {1, kInputZeroPoint};
  TfLiteAffineQuantization input_quant = {FloatArrayFromFloats(input_scales),
                                          IntArrayFromInts(input_zero_points),
                                          0};
  // Create input tensor of size 1x4x4x1.
  int input_shape[] = {4, 1, 4, 4, kInDepth};
  TfLiteIntArray* input_dims = IntArrayFromInts(input_shape);
  TfLiteTensor input_tensor = CreateTensor(kConvInput1x4x4x1, input_dims);
  input_tensor.params = {kInputScale, kInputZeroPoint};
  input_tensor.quantization = {kTfLiteAffineQuantization, &input_quant};

  // Filter quantization parameters.
  int filter_zero_points[kOutDepth + 1] = {kOutDepth, 0};
  float filter_scales[kOutDepth + 1] = {kOutDepth, 0.00448552053f};
  TfLiteAffineQuantization filter_quant;
  filter_quant.scale = FloatArrayFromFloats(filter_scales);
  filter_quant.zero_point = IntArrayFromInts(filter_zero_points);
  filter_quant.quantized_dimension = 0;

  // Create filter tensor of size 1x3x3x1.
  int filter_shape[] = {4, kOutDepth, 3, 3, kInDepth};
  TfLiteIntArray* filter_dims = IntArrayFromInts(filter_shape);
  TfLiteTensor filter_tensor = CreateTensor(kConvFilter1x3x3x1, filter_dims);
  filter_tensor.quantization = {kTfLiteAffineQuantization, &filter_quant};

  // Bias quantization parameters: same zero point, but different scale per
  // output channel.
  int bias_zero_points[kOutDepth + 1] = {kOutDepth, 0};
  float bias_scales[kOutDepth + 1] = {kOutDepth, 0.00001758864f};
  TfLiteAffineQuantization bias_quant;
  bias_quant.scale = FloatArrayFromFloats(bias_scales);
  bias_quant.zero_point = IntArrayFromInts(bias_zero_points);
  bias_quant.quantized_dimension = 0;

  // Create size 1 zero bias tensor.
  int bias_shape[] = {1, kOutDepth};
  TfLiteIntArray* bias_dims = IntArrayFromInts(bias_shape);
  TfLiteTensor bias_tensor = CreateTensor(kConvZeroBias, bias_dims);
  bias_tensor.quantization = {kTfLiteAffineQuantization, &bias_quant};

  // Output quantization parameters: same zero point and scale for all elements.
  const float output_scale = 0.00627814838f;
  const int output_zero_point = -7;
  float output_scales[] = {1, output_scale};
  int output_zero_points[] = {1, output_zero_point};
  TfLiteAffineQuantization output_quant = {FloatArrayFromFloats(output_scales),
                                           IntArrayFromInts(output_zero_points),
                                           0};

  // Create output tensor of 1x2x2x1.
  int8_t output_data[4 * 2 * 2 * kOutDepth];
  int output_shape[] = {4, 1, 2, 2, kOutDepth};
  TfLiteIntArray* output_dims = IntArrayFromInts(output_shape);
  const int output_dims_count = ElementCount(*output_dims);
  TfLiteTensor output_tensor = CreateTensor(output_data, output_dims);
  output_tensor.params = {output_scale, output_zero_point};
  output_tensor.quantization = {kTfLiteAffineQuantization, &output_quant};

  // The 3 inputs include the input, filter and bias tensors.
  constexpr int inputs_size = 3;
  constexpr int outputs_size = 1;
  constexpr int tensors_size = inputs_size + outputs_size;
  TfLiteTensor tensors[tensors_size] = {
      input_tensor,
      filter_tensor,
      bias_tensor,
      output_tensor,
  };

  TfLiteConvParams conv_params{tflite::testing::common_conv_params};
  conv_params.padding = kTfLitePaddingSame;

  ValidateConvGoldens(
      tensors, tensors_size, kConvGoldenOutput4x4InputPaddingSame2x2,
      output_dims_count, &conv_params, tflite::Register_CONV_2D(), output_data,
      1.0 /* tolerance */);
}

TEST(ConvTest, Int8Filter1x3x3x1ShouldMatchGoldenOddInputPaddingSame) {
  using tflite::ElementCount;
  using tflite::kConvFilter1x3x3x1;
  using tflite::kConvGoldenOutput5x5InputPaddingSame3x3;
  using tflite::kConvInput1x5x5x1;
  using tflite::kConvZeroBias;
  using tflite::testing::CreateTensor;
  using tflite::testing::FloatArrayFromFloats;
  using tflite::testing::IntArrayFromInts;
  using tflite::testing::ValidateConvGoldens;

  constexpr int kInDepth = 1;
  constexpr int kOutDepth = 1;

  // Input quantization parameters: same scale and zero point for all input
  // elements.
  constexpr float kInputScale = 0.00392120517f;
  constexpr int kInputZeroPoint = -128;
  float input_scales[] = {1, kInputScale};
  int input_zero_points[] = {1, kInputZeroPoint};
  TfLiteAffineQuantization input_quant = {FloatArrayFromFloats(input_scales),
                                          IntArrayFromInts(input_zero_points),
                                          0};
  // Create input tensor of size 1x5x5x1.
  int input_shape[] = {4, 1, 5, 5, kInDepth};
  TfLiteIntArray* input_dims = IntArrayFromInts(input_shape);
  TfLiteTensor input_tensor = CreateTensor(kConvInput1x5x5x1, input_dims);
  input_tensor.params = {kInputScale, kInputZeroPoint};
  input_tensor.quantization = {kTfLiteAffineQuantization, &input_quant};

  // Filter quantization parameters.
  int filter_zero_points[kOutDepth + 1] = {kOutDepth, 0};
  float filter_scales[kOutDepth + 1] = {kOutDepth, 0.00448552053f};
  TfLiteAffineQuantization filter_quant;
  filter_quant.scale = FloatArrayFromFloats(filter_scales);
  filter_quant.zero_point = IntArrayFromInts(filter_zero_points);
  filter_quant.quantized_dimension = 0;

  // Create filter tensor of size 1x3x3x1.
  int filter_shape[] = {4, kOutDepth, 3, 3, kInDepth};
  TfLiteIntArray* filter_dims = IntArrayFromInts(filter_shape);
  TfLiteTensor filter_tensor = CreateTensor(kConvFilter1x3x3x1, filter_dims);
  filter_tensor.quantization = {kTfLiteAffineQuantization, &filter_quant};

  // Bias quantization parameters: same zero point, but different scale per
  // output channel.
  int bias_zero_points[kOutDepth + 1] = {kOutDepth, 0};
  float bias_scales[kOutDepth + 1] = {kOutDepth, 0.00001758864f};
  TfLiteAffineQuantization bias_quant;
  bias_quant.scale = FloatArrayFromFloats(bias_scales);
  bias_quant.zero_point = IntArrayFromInts(bias_zero_points);
  bias_quant.quantized_dimension = 0;

  // Create size 1 zero bias tensor.
  int bias_shape[] = {1, kOutDepth};
  TfLiteIntArray* bias_dims = IntArrayFromInts(bias_shape);
  TfLiteTensor bias_tensor = CreateTensor(kConvZeroBias, bias_dims);
  bias_tensor.quantization = {kTfLiteAffineQuantization, &bias_quant};

  // Output quantization parameters: same zero point and scale for all elements.
  const float output_scale = 0.00627814838f;
  const int output_zero_point = -7;
  float output_scales[] = {1, output_scale};
  int output_zero_points[] = {1, output_zero_point};
  TfLiteAffineQuantization output_quant = {FloatArrayFromFloats(output_scales),
                                           IntArrayFromInts(output_zero_points),
                                           0};

  // Create output tensor.
  int8_t output_data[4 * 3 * 3 * kOutDepth];
  int output_shape[] = {4, 1, 3, 3, kOutDepth};
  TfLiteIntArray* output_dims = IntArrayFromInts(output_shape);
  const int output_dims_count = ElementCount(*output_dims);
  TfLiteTensor output_tensor = CreateTensor(output_data, output_dims);
  output_tensor.params = {output_scale, output_zero_point};
  output_tensor.quantization = {kTfLiteAffineQuantization, &output_quant};

  // The 3 inputs include the input, filter and bias tensors.
  constexpr int inputs_size = 3;
  constexpr int outputs_size = 1;
  constexpr int tensors_size = inputs_size + outputs_size;
  TfLiteTensor tensors[tensors_size] = {
      input_tensor,
      filter_tensor,
      bias_tensor,
      output_tensor,
  };

  TfLiteConvParams conv_params{tflite::testing::common_conv_params};
  conv_params.padding = kTfLitePaddingSame;

  ValidateConvGoldens(
      tensors, tensors_size, kConvGoldenOutput5x5InputPaddingSame3x3,
      output_dims_count, &conv_params, tflite::Register_CONV_2D(), output_data,
      1.0 /* tolerance */);
}

TEST(ConvTest, FilterDimsNotMatchingAffineQuantization) {
  const int output_dims_count = 12;
  int8_t output_data[output_dims_count];

  const float input_scale = 0.5f;
  const float output_scale = 1.0f;

  int8_t input_quantized[tflite::testing::kInputElements];
  int8_t filter_quantized[tflite::testing::kFilterElements];
  int32_t bias_quantized[tflite::testing::kBiasElements];
  int8_t golden_quantized[tflite::testing::kOutputElements];
  int zero_points[tflite::testing::kBiasElements + 1];
  float scales[tflite::testing::kBiasElements + 1];

  TfLiteIntArray* input_dims =
      tflite::testing::IntArrayFromInts(tflite::testing::kInputShape);
  TfLiteIntArray* filter_dims =
      tflite::testing::IntArrayFromInts(tflite::testing::kFilterShape);
  TfLiteIntArray* bias_dims =
      tflite::testing::IntArrayFromInts(tflite::testing::kBiasShape);
  TfLiteIntArray* output_dims =
      tflite::testing::IntArrayFromInts(tflite::testing::kOutputShape);

  int filter_zero_points[5];
  float filter_scales[5];
  TfLiteAffineQuantization filter_quant;
  TfLiteAffineQuantization bias_quant;
  TfLiteTensor input_tensor = tflite::testing::CreateQuantizedTensor(
      tflite::testing::kInputData, input_quantized, input_dims, input_scale, 0);
  TfLiteTensor filter_tensor =
      tflite::testing::CreateSymmetricPerChannelQuantizedTensor(
          tflite::testing::kFilterData, filter_quantized, filter_dims,
          filter_scales, filter_zero_points, &filter_quant,
          0 /* quantized dimension */);
  TfLiteTensor bias_tensor =
      tflite::testing::CreatePerChannelQuantizedBiasTensor(
          tflite::testing::kBiasData, bias_quantized, bias_dims, input_scale,
          &filter_scales[1], scales, zero_points, &bias_quant, 0);
  TfLiteTensor output_tensor = tflite::testing::CreateQuantizedTensor(
      output_data, output_dims, output_scale, 0 /* quantized dimension */);

  float input_scales[] = {1, input_scale};
  int input_zero_points[] = {1, 128};
  TfLiteAffineQuantization input_quant = {
      tflite::testing::FloatArrayFromFloats(input_scales),
      tflite::testing::IntArrayFromInts(input_zero_points), 0};
  input_tensor.quantization = {kTfLiteAffineQuantization, &input_quant};

  constexpr int inputs_size = 3;
  constexpr int outputs_size = 1;
  constexpr int tensors_size = inputs_size + outputs_size;
  TfLiteTensor tensors[tensors_size] = {
      input_tensor,
      filter_tensor,
      bias_tensor,
      output_tensor,
  };

  tflite::Quantize(tflite::testing::kGoldenData, golden_quantized,
                   output_dims_count, output_scale, 0);

  // Set filter quant to mismatched dimension.
  TfLiteAffineQuantization* quant = reinterpret_cast<TfLiteAffineQuantization*>(
      filter_tensor.quantization.params);

  // Choose arbitrary incorrect scale and zero point sizes which are neither 1
  // (for broadcast case) nor the quantized dimension size.
  quant->scale->size = 2;
  tflite::testing::ValidateConvFailsDuringPrepare(
      tensors, tensors_size, &tflite::testing::common_conv_params,
      tflite::Register_CONV_2D(), output_data);

  // Set scale back to correct dimension, and make zero point array too short.
  quant->scale->size = tflite::testing::kFilterShape[0];
  quant->zero_point->size = 2;
  tflite::testing::ValidateConvFailsDuringPrepare(
      tensors, tensors_size, &tflite::testing::common_conv_params,
      tflite::Register_CONV_2D(), output_data);
}

TEST(ConvTest, Int8Input32x1Filter32x32ShouldMatchGolden) {
  constexpr int kSampleSize = 32;
  constexpr int kNumFilters = 32;
  int input_shape[] = {4, 1, 1, 1, kSampleSize};
  int filter_shape[] = {4, kNumFilters, 1, 1, kSampleSize};
  int bias_shape[] = {1, kSampleSize};
  int output_shape[] = {4, 1, 1, 1, kSampleSize};
  float filter_values[kNumFilters * kSampleSize];
  float input_values[kSampleSize];
  float bias_values[kSampleSize];

  // Generated these outputs using the floating point reference conv kernel.
  // TODO(b/149942509): Do this comparison automatically on random inputs.
  float expected_output[kSampleSize] = {
      5168.000000,  3377.000000,  306.000000,   -4045.000000, -4556.000000,
      -1227.000000, 822.000000,   1591.000000,  5176.000000,  3385.000000,
      314.000000,   -4037.000000, -4548.000000, -1219.000000, 830.000000,
      1599.000000,  5184.000000,  3393.000000,  322.000000,   -4029.000000,
      -4540.000000, -1211.000000, 838.000000,   1607.000000,  5192.000000,
      3401.000000,  330.000000,   -4021.000000, -4532.000000, -1203.000000,
      846.000000,   1615.000000};

  for (int i = 0; i < kSampleSize; i++) {
    bias_values[i] = i;
    // Generate inputs from -16 to 15.
    input_values[i] = i - 16;
  }

  // Generate samples of varying values between -128 and 127.
  for (int i = 0; i < kNumFilters * kSampleSize; i++) {
    filter_values[i] = (i * 25) % 256 - 128;
  }

  TfLiteConvParams conv_params;
  conv_params.activation = kTfLiteActNone;
  conv_params.dilation_height_factor = 1;
  conv_params.dilation_width_factor = 1;
  conv_params.stride_height = 1;
  conv_params.stride_width = 1;
  conv_params.padding = kTfLitePaddingValid;

  TfLiteIntArray* input_dims = tflite::testing::IntArrayFromInts(input_shape);
  TfLiteIntArray* filter_dims = tflite::testing::IntArrayFromInts(filter_shape);
  TfLiteIntArray* bias_dims = tflite::testing::IntArrayFromInts(bias_shape);
  TfLiteIntArray* output_dims = tflite::testing::IntArrayFromInts(output_shape);
  const int output_dims_count = tflite::ElementCount(*output_dims);

  // Quantization Parameters.  All scales except output are 1.0, and all zero
  // points are 0. This direct-maps the values to floating point and makes it
  // easy to reason about them.
  int input_zero_point = 0;
  float input_scale = 1.0f;
  int filter_zero_point = 0;
  float filter_scale = 1.0f;
  int output_zero_point = 0;
  // Output scale of 50 is needed to accommodate a float range of [-6400, 6350]
  float output_scale = 50.0f;

  // Create per-tensor quantized int8_t input tensor.
  int8_t input_quantized[kSampleSize];
  TfLiteTensor input_tensor = tflite::testing::CreateQuantizedTensor(
      input_values, input_quantized, input_dims, input_scale, input_zero_point);
  // Set zero point and scale arrays with a single element for each.
  int input_zero_points[] = {1, input_zero_point};
  float input_scales[] = {1, input_scale};
  TfLiteAffineQuantization input_quant = {
      tflite::testing::FloatArrayFromFloats(input_scales),
      tflite::testing::IntArrayFromInts(input_zero_points), 0};
  input_tensor.quantization = {kTfLiteAffineQuantization, &input_quant};

  // Create per-tensor quantized int8_t filter tensor.
  int8_t filter_quantized[kNumFilters * kSampleSize];
  TfLiteTensor filter_tensor = tflite::testing::CreateQuantizedTensor(
      filter_values, filter_quantized, filter_dims, filter_scale,
      filter_zero_point);
  // Set zero point and scale arrays with a single element for each.
  int filter_zero_points[] = {1, filter_zero_point};
  float filter_scales[] = {1, filter_scale};
  TfLiteAffineQuantization filter_quant = {
      tflite::testing::FloatArrayFromFloats(filter_scales),
      tflite::testing::IntArrayFromInts(filter_zero_points), 0};
  filter_tensor.quantization = {kTfLiteAffineQuantization, &filter_quant};

  // Create per-tensor quantized int32_t bias tensor.
  int32_t bias_quantized[kSampleSize];
  tflite::SymmetricQuantize(bias_values, bias_quantized, kSampleSize,
                            input_scale * output_scale);
  TfLiteTensor bias_tensor =
      tflite::testing::CreateTensor(bias_quantized, bias_dims);

  // There is a single zero point of 0, and a single scale of
  // input_scale * filter_scale.
  int bias_zero_points[] = {1, 0};
  float bias_scales[] = {1, input_scale * filter_scale};
  TfLiteAffineQuantization bias_quant = {
      tflite::testing::FloatArrayFromFloats(bias_scales),
      tflite::testing::IntArrayFromInts(bias_zero_points), 0};
  bias_tensor.quantization = {kTfLiteAffineQuantization, &bias_quant};

  // Create per-tensor quantized int8_t output tensor.
  int8_t output_quantized[kSampleSize];
  TfLiteTensor output_tensor = tflite::testing::CreateQuantizedTensor(
      output_quantized, output_dims, output_scale, output_zero_point);
  // Set zero point and scale arrays with a single element for each.
  int output_zero_points[] = {1, output_zero_point};
  float output_scales[] = {1, output_scale};
  TfLiteAffineQuantization output_quant = {
      tflite::testing::FloatArrayFromFloats(output_scales),
      tflite::testing::IntArrayFromInts(output_zero_points), 0};
  output_tensor.quantization = {kTfLiteAffineQuantization, &output_quant};

  // The 3 inputs include the input, filter and bias tensors.
  constexpr int kInputsSize = 3;
  constexpr int kOutputsSize = 1;
  constexpr int kTensorsSize = kInputsSize + kOutputsSize;
  TfLiteTensor tensors[kTensorsSize] = {
      input_tensor,
      filter_tensor,
      bias_tensor,
      output_tensor,
  };

  int8_t golden_quantized[kSampleSize];
  tflite::Quantize(expected_output, golden_quantized, output_dims_count,
                   output_scale, output_zero_point);

  // Rounding errors due to quantization should not exceed 1.
  constexpr int kQuantizationTolerance = 1;

  tflite::testing::ValidateConvGoldens(
      tensors, kTensorsSize, golden_quantized, output_dims_count, &conv_params,
      tflite::Register_CONV_2D(), output_quantized, kQuantizationTolerance);
}

// This test is created based on
// https://github.com/tensorflow/tflite-micro/issues/329
// Input, output and filter are all 8 bits.
// Filter tensor is of dimension 8x3x3x3 with different scales per output
// channel. Some arbitrary parameters come from the above issue.
TEST(ConvTest, Int8Filter8x3x3x3PerChannelScaleRelu6ShouldMatchGolden) {
  using tflite::ElementCount;
  using tflite::kConvBiasQuantized8;
  using tflite::kConvFilter8x3x3x3;
  using tflite::kConvGoldenOutput1x16x16x8;
  using tflite::kConvInput1x32x32x3;
  using tflite::testing::CreateTensor;
  using tflite::testing::FloatArrayFromFloats;
  using tflite::testing::IntArrayFromInts;
  using tflite::testing::ValidateConvGoldens;

  constexpr int kInDepth = 3;
  constexpr int kOutDepth = 8;

  // Input quantization parameters: same scale and zero point for all input
  // elements.
  constexpr float kInputScale = 0.00784313772f;
  constexpr int kInputZeroPoint = -1;
  float input_scales[] = {1, kInputScale};
  int input_zero_points[] = {1, kInputZeroPoint};
  TfLiteAffineQuantization input_quant = {FloatArrayFromFloats(input_scales),
                                          IntArrayFromInts(input_zero_points),
                                          0};
  // Create input tensor of size 1x32x32x3.
  int input_shape[] = {4, 1, 32, 32, kInDepth};
  TfLiteIntArray* input_dims = IntArrayFromInts(input_shape);
  TfLiteTensor input_tensor = CreateTensor(kConvInput1x32x32x3, input_dims);
  input_tensor.params = {kInputScale, kInputZeroPoint};
  input_tensor.quantization = {kTfLiteAffineQuantization, &input_quant};

  // Filter quantization parameters: same zero point, but different scale per
  // output channel.
  int filter_zero_points[kOutDepth + 1] = {kOutDepth, 0, 0, 0, 0, 0, 0, 0, 0};
  float filter_scales[kOutDepth + 1] = {
      kOutDepth,      2.18926089e-05, 0.00453596329,
      0.000504297379, 0.00184638216,  0.00596635276,
      0.000199135626, 0.0047677448,   0.00193942268};
  TfLiteAffineQuantization filter_quant;
  filter_quant.scale = FloatArrayFromFloats(filter_scales);
  filter_quant.zero_point = IntArrayFromInts(filter_zero_points);
  filter_quant.quantized_dimension = 0;

  // Create filter tensor of size 8x3x3x3.
  int filter_shape[] = {4, kOutDepth, 3, 3, kInDepth};
  TfLiteIntArray* filter_dims = IntArrayFromInts(filter_shape);
  TfLiteTensor filter_tensor = CreateTensor(kConvFilter8x3x3x3, filter_dims);
  filter_tensor.quantization = {kTfLiteAffineQuantization, &filter_quant};

  // Bias quantization parameters: same zero point, but different scale per
  // output channel.
  int bias_zero_points[kOutDepth + 1] = {kOutDepth, 0, 0, 0, 0, 0, 0, 0, 0};
  float bias_scales[kOutDepth + 1] = {
      kOutDepth,      1.71706745e-07, 3.5576184e-05,
      3.95527377e-06, 1.44814294e-05, 4.67949249e-05,
      1.56184819e-06, 3.73940784e-05, 1.52111588e-05};
  TfLiteAffineQuantization bias_quant;
  bias_quant.scale = FloatArrayFromFloats(bias_scales);
  bias_quant.zero_point = IntArrayFromInts(bias_zero_points);
  bias_quant.quantized_dimension = 0;

  // Create per output channel bias of size 8
  int bias_shape[] = {1, kOutDepth};
  TfLiteIntArray* bias_dims = IntArrayFromInts(bias_shape);
  TfLiteTensor bias_tensor = CreateTensor(kConvBiasQuantized8, bias_dims);
  bias_tensor.quantization = {kTfLiteAffineQuantization, &bias_quant};

  // Output quantization parameters: same zero point and scale for all elements.
  const float output_scale = 0.0235294122f;
  const int output_zero_point = -128;
  float output_scales[] = {1, output_scale};
  int output_zero_points[] = {1, output_zero_point};
  TfLiteAffineQuantization output_quant = {FloatArrayFromFloats(output_scales),
                                           IntArrayFromInts(output_zero_points),
                                           0};

  // Create output tensor of 16x16x8
  int8_t output_data[1 * 16 * 16 * kOutDepth];
  int output_shape[] = {4, 1, 16, 16, kOutDepth};
  TfLiteIntArray* output_dims = IntArrayFromInts(output_shape);
  const int output_dims_count = ElementCount(*output_dims);
  TfLiteTensor output_tensor = CreateTensor(output_data, output_dims);
  output_tensor.params = {output_scale, output_zero_point};
  output_tensor.quantization = {kTfLiteAffineQuantization, &output_quant};

  // The 3 inputs include the input, filter and bias tensors.
  constexpr int inputs_size = 3;
  constexpr int outputs_size = 1;
  constexpr int tensors_size = inputs_size + outputs_size;
  TfLiteTensor tensors[tensors_size] = {
      input_tensor,
      filter_tensor,
      bias_tensor,
      output_tensor,
  };

  TfLiteConvParams conv_params{tflite::testing::common_conv_params};
  conv_params.activation = kTfLiteActRelu6;

  ValidateConvGoldens(tensors, tensors_size, kConvGoldenOutput1x16x16x8,
                      output_dims_count, &conv_params,
                      tflite::Register_CONV_2D(), output_data,
                      1.0 /* tolerance */);
}

// Grouped convolution (2 groups); not supported by the CMSIS-NN float kernel,
// so it must fall back to the reference kernel.
TEST(ConvTest, FloatGroupedConvFallsBackToReference) {
  int input_shape[] = {4, 1, 3, 3, 4};
  int filter_shape[] = {4, 4, 2, 2, 2};
  int bias_shape[] = {1, 4};
  int output_shape[] = {4, 1, 2, 2, 4};
  static float input_data[1 * 3 * 3 * 4];
  static float filter_data[4 * 2 * 2 * 2];
  static float bias_data[4];
  static float output_data[1 * 2 * 2 * 4];
  static const float kGolden[1 * 2 * 2 * 4] = {
      -1,   -1.8125, -0.5,   2,       1.25, -0.8125, 0.9375, 2.75,
      1.25, -1.0625, -0.125, -0.8125, -1,   0.5,     1.875,  0.5};
  TfLiteConvParams conv_params = {
      kTfLitePaddingValid, 1, 1, kTfLiteActNone, 1, 1, kTfLiteNoType};

  tflite::testing::TestConvFloatPattern(
      input_shape, input_data, filter_shape, filter_data, bias_shape, bias_data,
      output_shape, kGolden, output_data, &conv_params);
}

// Differential test: for every case in kConvFloatCases, compare the kernel
// under test against the portable reference_ops::Conv over a compact table of
// shapes and params (kernel sizes, SAME/VALID padding, strides, dilation, Relu/
// Relu6/None activations, asymmetric padding, patch-GEMM multi-tile/inexact
// tiling, and a no-bias case for CMSIS-NN). Inputs, filter and bias are
// generated procedurally and expected values are computed, not hardcoded.
TEST(ConvTest, FloatDispatchMatchesReference) {
  static float input_data[tflite::testing::kConvDiffMaxInputElements];
  static float filter_data[tflite::testing::kConvDiffMaxFilterElements];
  static float bias_data[tflite::testing::kConvDiffMaxBiasElements];
  static float output_data[tflite::testing::kConvDiffMaxOutputElements];
  static float reference_data[tflite::testing::kConvDiffMaxOutputElements];
  for (const auto& test_case : tflite::testing::kConvFloatCases) {
    MicroPrintf("  conv float case: %s", test_case.name);
    tflite::testing::TestConvFloatDifferential(test_case, input_data,
                                               filter_data, bias_data,
                                               output_data, reference_data);
  }
}

TF_LITE_MICRO_TESTS_MAIN
