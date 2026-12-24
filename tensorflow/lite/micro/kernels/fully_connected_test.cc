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

#include "tensorflow/lite/micro/kernels/internal/reference/fully_connected.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "tensorflow/lite/micro/builtin_op_data.h"
#include "tensorflow/lite/micro/kernels/internal/types.h"
#include "tensorflow/lite/micro/kernels/kernel_runner.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/micro_arena_constants.h"
#include "tensorflow/lite/micro/micro_common.h"
#include "tensorflow/lite/micro/micro_log.h"
#include "tensorflow/lite/micro/micro_utils.h"
#include "tensorflow/lite/micro/test_helpers.h"
#include "tensorflow/lite/micro/testing/micro_test_v2.h"

namespace tflite {
namespace testing {
namespace {

using micro::kFullyConnectedBiasTensor;
using micro::kFullyConnectedInputTensor;
using micro::kFullyConnectedOutputTensor;
using micro::kFullyConnectedWeightsTensor;

// Simple test data for 2x2x10 input 2x3x10 weights.
const int simple_input_size = 20;
int simple_input_dims[] = {2, 2, 10};
const float simple_input_data[] = {
    1, 2, 3, 4, 5, 6, 7, 8,  -9, -10,  // b = 0
    1, 2, 3, 4, 5, 6, 7, -8, 9,  -10,  // b = 1
};
const int simple_weights_size = 30;
int simple_weights_dims[] = {2, 3, 10};
const float simple_weights_data[] = {
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 0
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 1
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10,  // u = 2
};

int simple_bias_dims[] = {1, 3};
const float simple_bias_data[] = {1, 2, 3};

#if !defined(VISION_P6) && !defined(HEXAGON)

constexpr size_t simple_bias_size =
    std::extent<decltype(simple_bias_data)>::value;

#endif  // !defined(VISION_P6) && !defined(HEXAGON)

// TODO(b/258710417): INT4 isn't currently supported on Hexagon.
#if !defined(HEXAGON)
const float simple_int4_weights_data[] = {
    -2, -1, 0, 1, 2, 3, 4, 5, 6, 7,  // u = 0
    -2, -1, 0, 1, 2, 3, 4, 5, 6, 7,  // u = 1
    -2, -1, 0, 1, 2, 3, 4, 5, 6, 7,  // u = 2
};
const float simple_golden_null_bias_int4_weights[] = {
    -28, -28, -28, 0, 0, 0,
};
#endif
const float simple_golden[] = {
    24, 25, 26, 58, 59, 60,
};
const float simple_golden_null_bias[] = {
    23, 23, 23, 57, 57, 57,
};

const int simple_output_size = 6;
int simple_output_dims[] = {2, 2, 3};

// Test data for 2x2x10 input 2x3x10 weights with negative outputs to test relu.
const int relu_input_size = 20;
int relu_input_dims[] = {2, 2, 10};
const float relu_input_data[] = {
    1, 2, 3, 4, 5, 6, 7, 8,  -9, -10,  // b = 0
    1, 2, 3, 4, 5, 6, 7, -8, 9,  -10,  // b = 1
};
const int relu_weights_size = 30;
int relu_weights_dims[] = {2, 3, 10};
const float relu_weights_data[] = {
    1,  2,  3,  4,  5,  6,  7,  8,  9,  10,   // u = 0
    -1, -2, -3, -4, -5, -6, -7, -8, -9, -10,  // u = 1
    1,  2,  3,  4,  5,  6,  7,  8,  9,  10,   // u = 2
};
int relu_bias_dims[] = {1, 3};
const float relu_bias_data[] = {1, -2, 3};
const float relu_golden[] = {
    24, 0, 26, 58, 0, 60,
};
const int relu_output_size = 6;
int relu_output_dims[] = {2, 2, 3};

// Input and filter similar to real model. Input shape is 1x64 and output is
// 1x16.
const int representative_64x16_input_size = 64;
int representative_64x16_input_dims[] = {2, 1, 64};
const float representative_64x16_input_data[] = {
    0.0000, 0.1543, 0.0000, 0.0000, 1.8520, 0.0000, 4.7844, 1.1832,
    0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 1.5948, 0.0000,
    1.5948, 1.9549, 0.0000, 1.2347, 0.0000, 1.5948, 1.5948, 0.5145,
    0.0000, 0.0000, 0.0000, 0.0000, 2.6237, 0.0000, 0.0000, 0.0000,
    1.3890, 5.3503, 2.3665, 2.9838, 0.0000, 1.2861, 0.0000, 3.0867,
    0.9775, 0.0000, 5.9676, 0.0000, 0.0000, 1.4405, 0.5145, 2.5723,
    3.1896, 4.4757, 0.0000, 0.0000, 0.0000, 0.0000, 4.1671, 0.0000,
    2.8295, 3.0353, 0.0000, 2.7780, 0.0000, 0.0000, 0.0000, 0.0000};
const int representative_64x16_weights_size = 64 * 16;
int representative_64x16_weights_dims[] = {2, 16, 64};
const float representative_64x16_weights_data[] = {
    -0.1075, 0.1245,  0.1811,  -0.1302, -0.1868, 0.0679,  0.1245,  0.2321,
    -0.1981, -0.2094, 0.1358,  -0.1698, 0.0113,  0.0566,  0.1358,  -0.2490,
    0.0000,  -0.1189, -0.0170, -0.0396, -0.3113, 0.1641,  -0.4188, 0.0566,
    -0.4471, 0.4754,  -0.0396, 0.0113,  -0.0340, 0.0170,  0.0170,  0.1811,
    -0.0792, 0.4981,  0.2490,  -0.1924, 0.0792,  0.1868,  -0.1075, -0.3962,
    0.1358,  0.2547,  -0.1245, -0.0962, -0.0283, 0.4132,  -0.0057, -0.5150,
    0.1019,  0.1585,  -0.0962, -0.2207, -0.2377, 0.2830,  0.4471,  0.0170,
    0.0566,  0.2038,  0.1019,  -0.0226, 0.2830,  0.1415,  0.0283,  -0.0792,
    0.4301,  0.3226,  -0.1132, 0.4981,  -0.3849, -0.2943, -0.2547, -0.2264,
    0.0453,  -0.0170, 0.0396,  0.1415,  0.3000,  0.2547,  0.0962,  0.2151,
    -0.1585, -0.1302, -0.0057, -0.2773, 0.0283,  -0.0906, 0.1302,  -0.1075,
    -0.0566, 0.1755,  0.2773,  0.0283,  0.0566,  0.1528,  -0.0736, -0.2830,
    0.0792,  0.0962,  -0.2321, -0.0113, 0.2660,  -0.2887, -0.0566, 0.0057,
    -0.2547, -0.0679, -0.2321, 0.0340,  0.1868,  0.2490,  0.2264,  -0.3509,
    0.1585,  -0.0849, -0.0623, 0.1132,  0.3396,  -0.2490, 0.1528,  0.0679,
    0.1755,  0.4754,  -0.0057, -0.2151, -0.1415, -0.1302, -0.2717, 0.1641,
    0.5037,  -0.2321, 0.0170,  -0.1755, -0.1075, -0.0226, 0.2038,  -0.0340,
    -0.5150, -0.3113, 0.1472,  -0.0226, 0.1528,  0.1189,  -0.1472, 0.0396,
    -0.3000, -0.1924, -0.0283, 0.0283,  0.1641,  0.0736,  0.1472,  -0.1755,
    -0.1132, 0.0113,  -0.1868, -0.2604, -0.3283, -0.0509, 0.0283,  -0.0679,
    0.0623,  0.0792,  -0.0283, -0.0962, 0.0396,  0.1641,  0.4584,  0.3226,
    0.0226,  -0.1811, 0.2377,  -0.1019, 0.2321,  0.1811,  -0.1924, -0.0057,
    0.0736,  0.0113,  0.2547,  -0.2264, -0.0170, -0.0396, 0.1245,  -0.1415,
    0.1755,  0.3679,  -0.2377, -0.0396, -0.1585, -0.3000, -0.1641, -0.1302,
    -0.0396, -0.1698, 0.1189,  0.2434,  0.1132,  -0.1245, -0.1415, 0.0453,
    0.1868,  -0.0906, -0.1189, -0.0509, 0.0057,  -0.1189, -0.0057, 0.0170,
    -0.1924, 0.2207,  0.0792,  -0.4641, -0.2660, 0.2943,  0.1358,  -0.0340,
    -0.3339, -0.1189, 0.0906,  -0.4358, 0.0453,  -0.1755, 0.1415,  0.0340,
    0.1924,  -0.0057, 0.2321,  -0.2094, -0.1132, 0.0000,  0.1924,  -0.3000,
    0.0340,  -0.3396, -0.0906, -0.0340, 0.1641,  -0.0226, -0.1472, -0.1019,
    0.2377,  -0.0962, -0.3396, -0.5433, 0.0906,  0.2151,  -0.0679, 0.1755,
    0.1528,  0.0283,  -0.4188, -0.0340, -0.0057, -0.0679, 0.0509,  0.1472,
    -0.3849, -0.0113, 0.3962,  0.0849,  0.1472,  0.0340,  -0.1358, 0.1641,
    -0.2038, 0.2151,  -0.1189, -0.3679, 0.0906,  -0.0679, 0.5716,  -0.0057,
    -0.0736, 0.0113,  0.2830,  -0.2887, 0.0396,  0.0849,  -0.0736, -0.0736,
    -0.3679, 0.2264,  0.0113,  -0.1641, 0.0396,  -0.1132, -0.0623, 0.3113,
    0.5999,  -0.1415, 0.1472,  -0.2038, -0.1132, -0.2377, 0.0566,  0.1755,
    -0.0057, -0.0453, 0.0226,  0.1132,  0.1698,  0.0340,  -0.0226, 0.0226,
    0.4415,  -0.3792, 0.0792,  0.3736,  -0.5999, -0.3056, -0.1924, -0.1132,
    -0.0962, 0.0283,  0.0000,  -0.3339, -0.3226, 0.3679,  -0.0453, -0.1641,
    0.0170,  0.1302,  -0.0170, -0.0509, 0.1755,  -0.0283, -0.1302, -0.2887,
    -0.0679, 0.0340,  0.4641,  0.2321,  0.7188,  0.3339,  -0.1075, 0.4754,
    -0.0226, 0.3226,  -0.1528, -0.0849, 0.0509,  -0.1981, 0.0113,  0.2321,
    0.2773,  -0.1019, 0.4075,  0.0396,  0.0792,  0.1132,  -0.0906, -0.4188,
    0.1924,  -0.3679, -0.6396, 0.1358,  0.4981,  0.4132,  -0.0283, 0.3849,
    -0.3509, -0.0566, -0.0962, 0.3113,  -0.1811, 0.4019,  0.0453,  -0.0057,
    -0.1868, -0.2490, -0.0792, -0.3622, 0.1924,  -0.0453, -0.1528, -0.1811,
    0.5943,  -0.1302, 0.3170,  -0.0170, 0.0509,  -0.1528, -0.1755, 0.5547,
    0.2490,  -0.0906, 0.0000,  0.1698,  0.0000,  0.0340,  -0.1132, -0.0509,
    -0.1755, -0.2943, 0.1472,  0.0849,  0.0000,  0.1528,  -0.0566, 0.1528,
    -0.5264, -0.5320, -0.0736, 0.0566,  0.2604,  -0.4075, 0.0962,  -0.3453,
    -0.1415, 0.0057,  0.3905,  0.2830,  0.3679,  0.5320,  -0.2660, 0.0340,
    0.0736,  0.0057,  0.2207,  0.4471,  0.0849,  0.3000,  -0.0057, -0.0623,
    0.1415,  -0.0566, 0.5264,  -0.0340, 0.0226,  -0.0623, -0.0113, -0.5037,
    -0.4471, 0.0170,  -0.0396, -0.1358, -0.1698, 0.1924,  0.0057,  -0.1585,
    0.0849,  -0.1698, 0.0057,  -0.1245, -0.0170, -0.1755, -0.0792, 0.5264,
    0.1358,  0.2434,  0.1585,  -0.4188, -0.1472, -0.1358, -0.0849, -0.1189,
    0.5037,  0.0736,  -0.0453, -0.2434, 0.1868,  -0.0679, 0.1415,  -0.2717,
    0.2604,  0.0057,  -0.1528, -0.1811, 0.0226,  -0.1641, 0.3170,  -0.1981,
    0.1245,  0.0226,  0.0566,  0.2830,  -0.1755, 0.0396,  -0.2094, 0.1924,
    0.1698,  0.0283,  0.1641,  0.0849,  0.0000,  -0.1698, -0.1415, -0.3000,
    0.4471,  0.3056,  -0.0283, -0.4245, -0.0453, 0.0226,  0.0000,  -0.1075,
    -0.1528, -0.3226, 0.2773,  -0.2264, -0.1811, 0.1755,  -0.3566, -0.4188,
    0.1755,  -0.0057, 0.2038,  0.1075,  0.3679,  -0.0792, 0.2207,  -0.0453,
    0.3736,  0.2943,  -0.0113, -0.0623, 0.2264,  0.0113,  -0.0396, -0.2207,
    0.0453,  -0.2830, -0.1302, 0.0623,  -0.1924, -0.1811, -0.2717, 0.2830,
    0.2094,  0.0170,  -0.3170, -0.0283, -0.1189, -0.0509, -0.0566, -0.3622,
    0.1132,  -0.0906, 0.1132,  0.4019,  -0.4698, -0.1019, -0.1075, -0.2094,
    -0.2207, -0.0509, 0.0057,  0.1019,  -0.0509, 0.2264,  -0.5716, 0.0226,
    -0.4019, 0.1641,  -0.3000, 0.3849,  0.1245,  0.0679,  0.3056,  0.2377,
    0.0679,  -0.0170, -0.5377, -0.0170, 0.0057,  0.1358,  -0.1132, -0.2038,
    0.0679,  0.1075,  -0.2773, 0.5943,  0.0623,  -0.1472, 0.3566,  0.0396,
    -0.2377, 0.2604,  0.0849,  0.1358,  -0.3792, -0.0340, -0.1415, 0.3566,
    -0.3736, 0.1245,  0.0566,  0.3396,  0.0736,  0.4019,  -0.1528, 0.1075,
    0.0792,  -0.2547, 0.0453,  -0.1755, 0.1868,  -0.2547, 0.1075,  0.0623,
    0.1698,  -0.0170, 0.1585,  -0.0736, -0.4358, -0.0113, -0.6792, -0.0849,
    -0.0396, -0.6056, 0.1358,  0.1189,  0.2547,  0.1528,  0.2887,  0.0453,
    -0.1075, -0.3283, -0.0453, -0.0509, 0.2038,  0.2547,  0.0849,  -0.0566,
    -0.1698, 0.0509,  -0.0113, -0.1585, 0.1924,  -0.0792, -0.1868, 0.0509,
    -0.1698, -0.0849, -0.0170, 0.0453,  0.3170,  0.0906,  -0.5943, -0.1245,
    0.1585,  -0.1755, -0.2151, 0.0906,  0.1924,  0.3170,  -0.2490, -0.5660,
    -0.0283, 0.0962,  -0.1358, 0.1585,  0.0057,  -0.2604, 0.1189,  -0.0170,
    0.3509,  0.0623,  0.0679,  -0.1302, -0.0792, 0.0906,  -0.0792, 0.0849,
    -0.1924, 0.2604,  -0.1245, -0.3679, 0.0340,  0.0113,  -0.1698, 0.2490,
    0.0283,  0.1019,  -0.3736, 0.1019,  -0.2207, -0.0340, 0.3170,  0.1755,
    0.0962,  0.3226,  -0.0113, -0.1189, -0.2321, -0.0226, -0.2434, -0.0170,
    -0.1585, -0.0283, -0.1132, 0.0679,  -0.4188, -0.0453, 0.1528,  -0.1302,
    -0.3792, 0.1415,  -0.1358, -0.1811, 0.1302,  0.1415,  0.5207,  0.0509,
    -0.1358, -0.0396, -0.2434, 0.0396,  0.0792,  -0.2264, -0.1415, 0.0906,
    0.1245,  0.0170,  0.0623,  -0.1415, 0.2773,  -0.3566, -0.0396, 0.2887,
    0.4188,  0.1698,  -0.2547, 0.1132,  -0.0453, -0.0113, -0.1358, 0.1075,
    0.0566,  0.1075,  0.2604,  -0.0849, -0.2490, 0.1415,  0.0509,  -0.2151,
    0.0340,  0.1698,  0.0509,  -0.0906, 0.0566,  -0.1075, -0.2151, 0.2038,
    -0.1924, -0.0113, 0.2830,  0.1358,  -0.1189, 0.0113,  -0.5603, -0.2830,
    -0.2943, 0.0453,  -0.0396, 0.1358,  0.0566,  0.2038,  -0.3283, -0.0509,
    0.0509,  0.1641,  0.2094,  -0.2038, -0.1868, -0.1585, -0.2207, -0.1302,
    0.0396,  -0.1019, -0.0679, 0.1075,  -0.4584, -0.2207, 0.2434,  -0.0113,
    0.0849,  0.1755,  -0.3056, 0.1585,  -0.2547, 0.0453,  0.0906,  -0.1358,
    -0.0679, -0.0509, 0.0679,  -0.3509, 0.0057,  0.0453,  0.4132,  -0.1981,
    0.2264,  -0.0736, 0.1075,  0.0679,  -0.0906, -0.3113, 0.0509,  0.0849,
    0.2604,  0.0623,  -0.3113, 0.3849,  0.0000,  0.6396,  -0.2038, -0.1019,
    0.1245,  -0.0453, 0.1641,  0.1075,  -0.1075, -0.2660, -0.4528, -0.0566,
    -0.0170, 0.0453,  0.0340,  0.1189,  -0.2434, -0.0283, -0.1811, 0.2547,
    0.0000,  -0.0226, 0.4471,  0.1019,  -0.1472, 0.0849,  0.1075,  0.1075,
    0.0283,  -0.2773, 0.4415,  -0.1811, 0.2717,  0.3170,  0.0509,  0.0623,
    -0.0962, 0.1585,  -0.0792, -0.1811, -0.0792, -0.3283, 0.0962,  -0.1698,
    -0.0736, 0.0453,  0.0962,  -0.3566, -0.4584, 0.3396,  -0.4811, 0.3056,
    -0.1755, 0.2490,  -0.1698, -0.2377, -0.3339, -0.0453, 0.1811,  0.0736,
    0.0340,  -0.0962, -0.0113, -0.3056, -0.3339, 0.2038,  0.2038,  -0.1924,
    0.2547,  -0.4471, -0.0849, -0.2038, 0.3566,  -0.4811, 0.3453,  0.0849,
    0.1189,  0.3170,  -0.1358, 0.2717,  0.0113,  -0.4754, -0.1924, 0.4245,
    -0.2773, 0.3453,  0.2264,  0.2943,  0.5320,  0.2773,  -0.2264, -0.1019,
    -0.1132, -0.3962, 0.3679,  0.0509,  -0.0623, -0.0906, -0.5603, -0.1641,
    -0.3170, -0.2377, 0.1415,  -0.0509, 0.0792,  0.0170,  -0.0226, -0.0057,
    -0.1358, -0.4245, 0.3905,  0.3113,  0.0340,  -0.1189, 0.2887,  -0.2943,
    -0.3056, 0.2434,  0.1019,  -0.0170, 0.3849,  0.1528,  -0.0736, -0.0170,
    0.0792,  0.1755,  0.0509,  0.3509,  0.1472,  0.1528,  0.1472,  0.0057,
    0.0113,  -0.0113, -0.3283, -0.3962, -0.0792, -0.1245, -0.0283, -0.1868,
    0.4019,  0.2943,  -0.0906, -0.2321, 0.6056,  0.1189,  0.0340,  -0.2207,
    -0.0453, 0.3339,  0.2377,  -0.1641, 0.3736,  0.2151,  -0.2547, 0.0453,
    0.1924,  -0.1019, -0.0340, -0.2207, 0.3962,  -0.4471, -0.2547, -0.2151,
    -0.3736, 0.0283,  0.1189,  0.0283,  0.0736,  0.0396,  0.1019,  0.0283,
    0.0170,  0.2321,  0.3509,  -0.0226, -0.0226, 0.0736,  0.0283,  0.1641,
    -0.0906, 0.1811,  0.0226,  0.5716,  -0.0396, -0.0509, -0.1641, -0.0509,
    0.4132,  -0.2604, 0.1019,  -0.0283, -0.0340, 0.0453,  0.1472,  -0.0057,
    0.2717,  -0.2094, 0.3396,  0.0340,  0.1245,  0.2547,  -0.5886, 0.2717,
    -0.0906, 0.1641,  0.0962,  -0.0792, -0.0113, 0.2264,  -0.0736, 0.3170,
    0.0623,  0.0679,  0.0623,  -0.0792, -0.2207, 0.1924,  0.1245,  -0.2773};
int representative_64x16_bias_dims[] = {1, 16};
const float representative_64x16_bias_data[] = {
    -0.0084, 0.0006,  0.0000,  0.0000,  -0.0087, -0.0006, -0.0003, -0.0003,
    0.0006,  -0.0003, -0.0003, -0.0003, -0.0253, 0.0012,  0.0000,  0.0000};
const float representative_64x16_golden[] = {
    3.8624,  -2.9580, 4.3043,  -1.2844, -1.5769, -2.7998, -0.1011, -3.4029,
    -1.0557, -7.1931, -1.4852, -0.4163, 1.7186,  -0.6965, 0.3580,  2.7378};
const int representative_64x16_output_size = 16;
int representative_64x16_output_dims[] = {2, 1, 16};

constexpr int kMaxTensors = 4;

template <typename T>
void ValidateFullyConnectedGoldens(TfLiteTensor* tensors,
                                   const int tensors_size, bool null_bias,
                                   const TfLiteFusedActivation activation,
                                   const float tolerance, const int output_len,
                                   const T* golden, T* output_data) {
  TfLiteFullyConnectedParams builtin_data = {
      activation,
      kTfLiteFullyConnectedWeightsFormatDefault,
      false,
      false,
      kTfLiteNoType,
      nullptr,
      0};

  // Avoid variable length array warning.
  constexpr int inputs_array_len = 4;
  constexpr int outputs_array_len = 2;
  int inputs_array_data[inputs_array_len];
  int outputs_array_data[outputs_array_len];

  outputs_array_data[0] = 1;
  inputs_array_data[1] = 0;
  inputs_array_data[2] = 1;

  if (null_bias) {
    inputs_array_data[0] = 2;
    outputs_array_data[1] = 2;
  } else {
    inputs_array_data[0] = 3;
    inputs_array_data[3] = 2;
    outputs_array_data[1] = 3;
  }

  TfLiteIntArray* inputs_array = IntArrayFromInts(inputs_array_data);
  TfLiteIntArray* outputs_array = IntArrayFromInts(outputs_array_data);

  tensors[1].allocation_type = kTfLiteMmapRo;
  if (!null_bias) {
    tensors[2].allocation_type = kTfLiteMmapRo;
  }

  const TFLMRegistration registration = Register_FULLY_CONNECTED();
  micro::KernelRunner runner(registration, tensors, tensors_size, inputs_array,
                             outputs_array,
                             reinterpret_cast<void*>(&builtin_data), nullptr);

  ASSERT_EQ(runner.InitAndPrepare(), kTfLiteOk);
  ASSERT_EQ(runner.Invoke(), kTfLiteOk);

  for (int i = 0; i < output_len; ++i) {
    EXPECT_NEAR(golden[i], output_data[i], tolerance);
  }
}

void TestFullyConnectedFloat(int* input_dims_data, const float* input_data,
                             int* weights_dims_data, const float* weights_data,
                             int* bias_dims_data, const float* bias_data,
                             const float* golden, int* output_dims_data,
                             TfLiteFusedActivation activation,
                             float* output_data) {
  TfLiteIntArray* input_dims = IntArrayFromInts(input_dims_data);
  TfLiteIntArray* weights_dims = IntArrayFromInts(weights_dims_data);
  TfLiteIntArray* bias_dims = IntArrayFromInts(bias_dims_data);
  TfLiteIntArray* output_dims = IntArrayFromInts(output_dims_data);
  const int output_dims_count = ElementCount(*output_dims);
  bool null_bias = bias_data == nullptr ? true : false;

  const int inputs_size = null_bias ? 2 : 3;
  constexpr int outputs_size = 1;
  const int tensors_size = inputs_size + outputs_size;
  TfLiteTensor tensors[kMaxTensors];

  tensors[0] = CreateTensor(input_data, input_dims);
  tensors[1] = CreateTensor(weights_data, weights_dims);

  if (null_bias) {
    tensors[2] = CreateTensor(output_data, output_dims);
  } else {
    tensors[2] = CreateTensor(bias_data, bias_dims);
    tensors[3] = CreateTensor(output_data, output_dims);
  }

  ValidateFullyConnectedGoldens(tensors, tensors_size, null_bias, activation,
                                1e-4f, output_dims_count, golden, output_data);
}

template <typename dataT, typename weightT, typename biasT>
void TestFullyConnectedQuantized(
    int* input_dims_data, const float* input_data, dataT* input_quantized,
    const float input_scale, const int input_zero_point, int* weights_dims_data,
    const float* weights_data, weightT* weights_quantized,
    const float weights_scale, const int weights_zero_point,
    int* bias_dims_data, const float* bias_data, biasT* bias_quantized,
    const float* golden, dataT* golden_quantized, int* output_dims_data,
    const float output_scale, const int output_zero_point,
    TfLiteFusedActivation activation, dataT* output_data,
    TfLiteType weights_packed_type = kTfLiteNoType) {
  TfLiteIntArray* input_dims = IntArrayFromInts(input_dims_data);
  TfLiteIntArray* weights_dims = IntArrayFromInts(weights_dims_data);
  TfLiteIntArray* bias_dims = IntArrayFromInts(bias_dims_data);
  TfLiteIntArray* output_dims = IntArrayFromInts(output_dims_data);
  const int output_dims_count = ElementCount(*output_dims);
  bool null_bias = bias_data == nullptr ? true : false;

  constexpr int array_size = 4;  // Avoid variable length array warning.
  const int inputs_size = null_bias ? 2 : 3;
  constexpr int outputs_size = 1;
  const int tensors_size = inputs_size + outputs_size;
  TfLiteTensor tensors[array_size];

  tensors[0] = CreateQuantizedTensor(input_data, input_quantized, input_dims,
                                     input_scale, input_zero_point);
  tensors[1] = CreateQuantizedTensor(
      weights_data, weights_quantized, weights_dims, weights_scale,
      weights_zero_point, false, weights_packed_type);
  if (null_bias) {
    tensors[2] = CreateQuantizedTensor(output_data, output_dims, output_scale,
                                       output_zero_point);
  } else {
    tensors[2] = CreateQuantizedBiasTensor(bias_data, bias_quantized, bias_dims,
                                           input_scale, weights_scale),
    tensors[3] = CreateQuantizedTensor(output_data, output_dims, output_scale,
                                       output_zero_point);
  }

  Quantize(golden, golden_quantized, output_dims_count, output_scale,
           output_zero_point);

  ValidateFullyConnectedGoldens(tensors, tensors_size, null_bias, activation,
                                0.0f, output_dims_count, golden_quantized,
                                output_data);
}

template <typename dataT, typename weightT, typename biasT>
void TestFullyConnectedQuantizedPerChannel(
    int* input_dims_data, const float* input_data, dataT* input_quantized,
    const float input_scale, const int input_zero_point, int* weights_dims_data,
    const float* weights_data, weightT* weights_quantized,
    float* weights_scales, int* weights_zero_points, int* bias_dims_data,
    const float* bias_data, biasT* bias_quantized, const float* golden,
    dataT* golden_quantized, int* output_dims_data, const float output_scale,
    const int output_zero_point, TfLiteFusedActivation activation,
    dataT* output_data, TfLiteType weights_packed_type = kTfLiteNoType) {
  TfLiteIntArray* input_dims = IntArrayFromInts(input_dims_data);
  TfLiteIntArray* weights_dims = IntArrayFromInts(weights_dims_data);
  TfLiteIntArray* bias_dims = IntArrayFromInts(bias_dims_data);
  TfLiteIntArray* output_dims = IntArrayFromInts(output_dims_data);
  const int output_dims_count = ElementCount(*output_dims);
  bool null_bias = bias_data == nullptr ? true : false;

  constexpr int array_size = 4;  // Avoid variable length array warning.
  const int inputs_size = null_bias ? 2 : 3;
  constexpr int outputs_size = 1;
  const int tensors_size = inputs_size + outputs_size;
  TfLiteTensor tensors[array_size];
  TfLiteAffineQuantization weights_quant, bias_quant;
  float bias_scales[5];
  int bias_zero_points[5];

  tensors[0] = CreateQuantizedTensor(input_data, input_quantized, input_dims,
                                     input_scale, input_zero_point);
  tensors[1] = CreateSymmetricPerChannelQuantizedTensorWithoutScaleEstimation(
      weights_data, weights_quantized, weights_dims, weights_scales,
      weights_zero_points, &weights_quant, 0 /* quantized dimension */, false,
      weights_packed_type);

  if (null_bias) {
    tensors[2] = CreateQuantizedTensor(output_data, output_dims, output_scale,
                                       output_zero_point);
  } else {
    tensors[2] = CreatePerChannelQuantizedBiasTensor(
        bias_data, bias_quantized, bias_dims, input_scale, &weights_scales[1],
        bias_scales, bias_zero_points, &bias_quant,
        0 /* quantized dimension */);
    tensors[3] = CreateQuantizedTensor(output_data, output_dims, output_scale,
                                       output_zero_point);
  }

  Quantize(golden, golden_quantized, output_dims_count, output_scale,
           output_zero_point);
  ValidateFullyConnectedGoldens(tensors, tensors_size, null_bias, activation,
                                1.0f /* tolerance */, output_dims_count,
                                golden_quantized, output_data);
}

// --- Table-driven differential float test ---------------------------------
//
// Mirrors the structure introduced for CONV_2D in #3823. One differential test
// compares the kernel under test (CMSIS-NN in a CMSIS-NN build, reference
// otherwise) against the portable reference_ops::FullyConnected over a compact
// table of shapes and params. Inputs, weights and bias are generated
// procedurally and expected values are computed, not hardcoded.

// Fills `data` with multiples of 0.25 in [-1, 1]. Products and sums of these
// values are exact in float32, so the result does not depend on the order in
// which a kernel accumulates them.
void FillFcTestPattern(float* data, int size, int seed) {
  for (int i = 0; i < size; ++i) {
    data[i] = static_cast<float>((i * 7 + seed) % 9 - 4) * 0.25f;
  }
}

// Fills `data` with values k / 7 in [-11/7, 11/7]. These are not exactly
// representable, so the result depends on the accumulation order.
void FillFcTestPatternInexact(float* data, int size, int seed) {
  for (int i = 0; i < size; ++i) {
    data[i] = static_cast<float>((i * 13 + seed) % 23 - 11) / 7.0f;
  }
}

// One differential test case. Shapes use TfLite's {rank, d0, d1, ...} form.
// The weights are a dense [output_depth, accum_depth] matrix and the bias,
// when present, has shape {1, output_depth}.
struct FcFloatTestCase {
  const char* name;
  int input_shape[6];    // {rank, ...}, last dim is accum_depth
  int weights_shape[3];  // {2, output_depth, accum_depth}
  int output_shape[6];   // {rank, ...}, last dim is output_depth
  TfLiteFusedActivation activation;
  bool has_bias;
  bool keep_num_dims;
  bool inexact_data;
};

// Scratch buffers are sized for the largest case in kFcFloatCases and shared
// across every case.
constexpr int kFcDiffMaxInputElements = 64;     // 2*2*8 keep_num_dims / 2*20
constexpr int kFcDiffMaxWeightsElements = 160;  // 7*20 large accum
constexpr int kFcDiffMaxBiasElements = 9;       // remainder out channels
constexpr int kFcDiffMaxOutputElements = 32;    // 3*8 batch / keep_num_dims
constexpr int kFcDiffMaxTensors = 4;
constexpr float kFcEvalSentinel = 123456.0f;

// The table exercises batch 1 and >1, keep_num_dims true/false, None/Relu/Relu6
// activations, with and without a bias, output depths that are not multiples of
// the CMSIS-NN MVE tiling width (remainders 5, 7, 9), and both exactly and
// inexactly representable data.
const FcFloatTestCase kFcFloatCases[] = {
    // batch 1, no activation, with bias.
    {"Batch1NoneBias",
     {2, 1, 16},
     {2, 8, 16},
     {2, 1, 8},
     kTfLiteActNone,
     true,
     false,
     false},
    // batch 3, Relu, with bias.
    {"Batch3ReluBias",
     {2, 3, 12},
     {2, 8, 12},
     {2, 3, 8},
     kTfLiteActRelu,
     true,
     false,
     false},
    // batch 2, Relu6, with bias; 4 output channels.
    {"Batch2Relu6Bias",
     {2, 2, 10},
     {2, 4, 10},
     {2, 2, 4},
     kTfLiteActRelu6,
     true,
     false,
     false},
    // batch 2, no activation, without a bias; 5 output channels (tiling
    // remainder). Null bias runs on every port (see SimpleTestNullBias).
    {"Batch2NoneNoBiasOut5",
     {2, 2, 8},
     {2, 5, 8},
     {2, 2, 5},
     kTfLiteActNone,
     false,
     false,
     false},
    // batch 2, 9 output channels (tiling remainder past a full 8-wide block),
    // inexact data so MVE accumulation order is exercised.
    {"Batch2Out9Inexact",
     {2, 2, 5},
     {2, 9, 5},
     {2, 2, 9},
     kTfLiteActNone,
     true,
     false,
     true},
    // keep_num_dims with a rank-3 input/output; batch = 2 * 2 = 4.
    {"KeepNumDims3D",
     {3, 2, 2, 8},
     {2, 6, 8},
     {3, 2, 2, 6},
     kTfLiteActNone,
     true,
     true,
     false},
    // keep_num_dims with a rank-3 input/output, Relu; 7 output channels
    // (tiling remainder), batch = 1 * 3 = 3.
    {"KeepNumDims3DReluOut7",
     {3, 1, 3, 10},
     {2, 7, 10},
     {3, 1, 3, 7},
     kTfLiteActRelu,
     true,
     true,
     false},
    // large accumulation depth with inexact data; 7 output channels.
    {"Batch2LargeAccumInexact",
     {2, 2, 20},
     {2, 7, 20},
     {2, 2, 7},
     kTfLiteActNone,
     true,
     false,
     true},
};

// Builds a RuntimeShape from a {rank, d0, d1, ...} array.
RuntimeShape FcRuntimeShapeFromInts(const int* shape) {
  RuntimeShape runtime_shape(shape[0]);
  for (int i = 0; i < shape[0]; ++i) {
    runtime_shape.SetDim(i, shape[i + 1]);
  }
  return runtime_shape;
}

// Runs one float fully connected layer twice: once through the kernel under
// test (Register_FULLY_CONNECTED, CMSIS-NN in a CMSIS-NN build) and once
// through the portable reference_ops::FullyConnected, then checks the two
// outputs agree. This is a differential test: the expected values are computed,
// not hardcoded.
void TestFcFloatDifferential(const FcFloatTestCase& tc, float* input_data,
                             float* weights_data, float* bias_data,
                             float* output_data, float* reference_data,
                             TfLiteFullyConnectedWeightsFormat weights_format =
                                 kTfLiteFullyConnectedWeightsFormatDefault,
                             bool change_output_shape_after_prepare = false,
                             bool expect_reference_with_eval_shape = false) {
  // IntArrayFromInts reinterprets the array as a TfLiteIntArray, so copy the
  // shapes out of the const table into mutable locals.
  int input_shape[6];
  int weights_shape[3];
  int output_shape[6];
  memcpy(input_shape, tc.input_shape, sizeof(input_shape));
  memcpy(weights_shape, tc.weights_shape, sizeof(weights_shape));
  memcpy(output_shape, tc.output_shape, sizeof(output_shape));
  const int output_depth = tc.weights_shape[1];
  int bias_shape[] = {1, output_depth};
  int eval_output_shape[] = {5, 1, 1, 1, 1, output_depth};
  const int eval_output_count =
      ElementCount(*IntArrayFromInts(eval_output_shape));

  TfLiteIntArray* input_dims = IntArrayFromInts(input_shape);
  TfLiteIntArray* weights_dims = IntArrayFromInts(weights_shape);
  TfLiteIntArray* output_dims = IntArrayFromInts(output_shape);
  const int input_count = ElementCount(*input_dims);
  const int weights_count = ElementCount(*weights_dims);
  const int output_count = ElementCount(*output_dims);
  const int bias_count = output_depth;
  ASSERT_LE(input_count, kFcDiffMaxInputElements);
  ASSERT_LE(weights_count, kFcDiffMaxWeightsElements);
  ASSERT_LE(bias_count, kFcDiffMaxBiasElements);
  ASSERT_LE(output_count, kFcDiffMaxOutputElements);

  void (*fill)(float*, int, int) =
      tc.inexact_data ? FillFcTestPatternInexact : FillFcTestPattern;
  fill(input_data, input_count, 1);
  fill(weights_data, weights_count, 2);
  if (tc.has_bias) {
    fill(bias_data, bias_count, 3);
  }

  // Run the kernel under test through KernelRunner.
  TfLiteFullyConnectedParams builtin_data = {tc.activation,
                                             weights_format,
                                             tc.keep_num_dims,
                                             false,
                                             kTfLiteNoType,
                                             nullptr,
                                             0};

  TfLiteTensor tensors[kFcDiffMaxTensors];
  int tensors_size = 0;
  tensors[tensors_size++] = CreateTensor(input_data, input_dims);
  tensors[tensors_size++] = CreateTensor(weights_data, weights_dims);
  if (tc.has_bias) {
    tensors[tensors_size++] =
        CreateTensor(bias_data, IntArrayFromInts(bias_shape));
  }
  tensors[tensors_size++] = CreateTensor(output_data, output_dims);
  // Mark weights and bias as read-only, matching how a real model presents
  // them (the CMSIS-NN int8 path keys constant-folding off this).
  tensors[1].allocation_type = kTfLiteMmapRo;
  if (tc.has_bias) {
    tensors[2].allocation_type = kTfLiteMmapRo;
  }

  int inputs_with_bias[] = {3, 0, 1, 2};
  int inputs_without_bias[] = {2, 0, 1};
  int* inputs_array_data = tc.has_bias ? inputs_with_bias : inputs_without_bias;
  int outputs_array_data[] = {1, tensors_size - 1};
  micro::KernelRunner runner(Register_FULLY_CONNECTED(), tensors, tensors_size,
                             IntArrayFromInts(inputs_array_data),
                             IntArrayFromInts(outputs_array_data),
                             &builtin_data);
  ASSERT_EQ(runner.InitAndPrepare(), kTfLiteOk);
  if (change_output_shape_after_prepare) {
    // The rank-5 eval-time shape would be rejected by
    // IsCmsisFloat32FullyConnectedSupported and has fewer elements than the
    // prepared output. Supported nodes must keep the CMSIS dispatch selected
    // in Prepare; unsupported nodes must stay on the reference path. A
    // supported bufferless node leaves buffer_idx at the invalid scratch
    // index, so this also proves Eval uses cmsis_f32_buffer_size rather than
    // buffer_idx to select the CMSIS-NN kernel.
    tensors[tensors_size - 1].dims = IntArrayFromInts(eval_output_shape);
    for (int i = 0; i < output_count; ++i) {
      output_data[i] = kFcEvalSentinel;
    }
  }
  ASSERT_EQ(runner.Invoke(), kTfLiteOk);

  // Compute the expected output with the portable reference kernel.
  micro::FullyConnectedParams op_params;
  micro::CalculateActivationRange(tc.activation,
                                  &op_params.float_activation_min,
                                  &op_params.float_activation_max);

  const RuntimeShape input_rt = FcRuntimeShapeFromInts(input_shape);
  const RuntimeShape weights_rt = FcRuntimeShapeFromInts(weights_shape);
  const int* expected_output_shape =
      expect_reference_with_eval_shape ? eval_output_shape : output_shape;
  const RuntimeShape output_rt = FcRuntimeShapeFromInts(expected_output_shape);
  // Build the bias shape as a named local and pass it directly. Selecting it
  // with `tc.has_bias ? bias_rt : RuntimeShape()` would make the ternary a
  // prvalue and copy-construct a RuntimeShape; that copy is miscompiled by
  // arm-none-eabi-g++ at -O2 (the copy's dim becomes 0), as seen in #3823.
  RuntimeShape bias_rt(tc.has_bias ? 1 : 0);
  if (tc.has_bias) {
    bias_rt.SetDim(0, bias_count);
  }
  micro::reference_ops::FullyConnected(
      op_params, input_rt, input_data, weights_rt, weights_data, bias_rt,
      tc.has_bias ? bias_data : nullptr, output_rt, reference_data);

  // Exact patterns must match to 1e-5; inexact patterns may differ by a few
  // ULP depending on accumulation order, so a small relative term is added.
  const float rel_tolerance = tc.inexact_data ? 1e-5f : 0.0f;
  const int expected_output_count =
      expect_reference_with_eval_shape ? eval_output_count : output_count;
  for (int i = 0; i < expected_output_count; ++i) {
    EXPECT_NEAR(reference_data[i], output_data[i],
                1e-5f + rel_tolerance * std::fabs(reference_data[i]));
  }
  if (change_output_shape_after_prepare && expect_reference_with_eval_shape) {
    for (int i = expected_output_count; i < output_count; ++i) {
      EXPECT_EQ(kFcEvalSentinel, output_data[i]);
    }
  }
}

}  // namespace
}  // namespace testing
}  // namespace tflite

TEST(FullyConnectedTest, SimpleTest) {
  float output_data[tflite::testing::simple_output_size];
  tflite::testing::TestFullyConnectedFloat(
      tflite::testing::simple_input_dims, tflite::testing::simple_input_data,
      tflite::testing::simple_weights_dims,
      tflite::testing::simple_weights_data, tflite::testing::simple_bias_dims,
      tflite::testing::simple_bias_data, tflite::testing::simple_golden,
      tflite::testing::simple_output_dims, kTfLiteActNone, output_data);
}

TEST(FullyConnectedTest, SimpleTestNullBias) {
  float output_data[tflite::testing::simple_output_size];
  tflite::testing::TestFullyConnectedFloat(
      tflite::testing::simple_input_dims, tflite::testing::simple_input_data,
      tflite::testing::simple_weights_dims,
      tflite::testing::simple_weights_data, nullptr, nullptr,
      tflite::testing::simple_golden_null_bias,
      tflite::testing::simple_output_dims, kTfLiteActNone, output_data);
}

TEST(FullyConnectedTest, SimpleTestQuantizedInt8) {
  const float input_scale = 1.0f;
  const int input_zero_point = -1;
  const float weights_scale = 1.0f;
  const int weights_zero_point = 0;
  const float output_scale = 0.5f;
  const int output_zero_point = -1;

  int8_t input_quantized[tflite::testing::simple_input_size];
  int8_t weights_quantized[tflite::testing::simple_weights_size];
  int32_t bias_quantized[tflite::testing::simple_output_size];
  int8_t golden_quantized[tflite::testing::simple_output_size];
  int8_t output_data[tflite::testing::simple_output_size];

  tflite::testing::TestFullyConnectedQuantized(
      tflite::testing::simple_input_dims, tflite::testing::simple_input_data,
      input_quantized, input_scale, input_zero_point,
      tflite::testing::simple_weights_dims,
      tflite::testing::simple_weights_data, weights_quantized, weights_scale,
      weights_zero_point, tflite::testing::simple_bias_dims,
      tflite::testing::simple_bias_data, bias_quantized,
      tflite::testing::simple_golden, golden_quantized,
      tflite::testing::simple_output_dims, output_scale, output_zero_point,
      kTfLiteActNone, output_data);
}

#if !defined(HEXAGON)

#if !defined(VISION_P6)

TEST(FullyConnectedTest, SimpleTestQuantizedPerChannelInt8) {
  const float input_scale = 0.5f;
  const int input_zero_point = -1;
  const float output_scale = 1.0f;
  const int output_zero_point = -1;
  int weights_zero_points[tflite::testing::simple_bias_size + 1] = {
      tflite::testing::simple_bias_size, 0, 0, 0};
  float weights_scales[tflite::testing::simple_bias_size + 1] = {
      tflite::testing::simple_bias_size, 0.2f, 0.25f, 0.5f};

  int8_t input_quantized[tflite::testing::simple_input_size];
  int8_t weights_quantized[tflite::testing::simple_weights_size];
  int32_t bias_quantized[tflite::testing::simple_output_size];
  int8_t golden_quantized[tflite::testing::simple_output_size];
  int8_t output_data[tflite::testing::simple_output_size];

  tflite::testing::TestFullyConnectedQuantizedPerChannel(
      tflite::testing::simple_input_dims, tflite::testing::simple_input_data,
      input_quantized, input_scale, input_zero_point,
      tflite::testing::simple_weights_dims,
      tflite::testing::simple_weights_data, weights_quantized, weights_scales,
      weights_zero_points, tflite::testing::simple_bias_dims,
      tflite::testing::simple_bias_data, bias_quantized,
      tflite::testing::simple_golden, golden_quantized,
      tflite::testing::simple_output_dims, output_scale, output_zero_point,
      kTfLiteActNone, output_data);
}
#endif  // !defined(VISION_P6)

TEST(FullyConnectedTest, SimpleTestQuantizedInt16) {
  const float input_scale = 128.0 / 65536;
  const int input_zero_point = 0;
  const float weights_scale = 1.0f;
  const int weights_zero_point = 0;
  const float output_scale = 128.0 / 65536;
  const int output_zero_point = 0;

  int16_t input_quantized[tflite::testing::simple_input_size];
  int8_t weights_quantized[tflite::testing::simple_weights_size];
  int64_t bias_quantized[tflite::testing::simple_output_size];
  int16_t golden_quantized[tflite::testing::simple_output_size];
  int16_t output_data[tflite::testing::simple_output_size];

  tflite::testing::TestFullyConnectedQuantized(
      tflite::testing::simple_input_dims, tflite::testing::simple_input_data,
      input_quantized, input_scale, input_zero_point,
      tflite::testing::simple_weights_dims,
      tflite::testing::simple_weights_data, weights_quantized, weights_scale,
      weights_zero_point, tflite::testing::simple_bias_dims,
      tflite::testing::simple_bias_data, bias_quantized,
      tflite::testing::simple_golden, golden_quantized,
      tflite::testing::simple_output_dims, output_scale, output_zero_point,
      kTfLiteActNone, output_data);
}

#if !defined(VISION_P6) && !defined(CMSIS_NN)

TEST(FullyConnectedTest, SimpleTestPerChannelQuantizedInt16) {
  const float input_scale = 128.0 / 65536;
  const int input_zero_point = 0;
  const float output_scale = 128.0 / 65536;
  const int output_zero_point = 0;
  int weights_zero_points[tflite::testing::simple_bias_size + 1] = {
      tflite::testing::simple_bias_size, 0, 0, 0};
  float weights_scales[tflite::testing::simple_bias_size + 1] = {
      tflite::testing::simple_bias_size, 0.2f, 0.25f, 0.5f};

  int16_t input_quantized[tflite::testing::simple_input_size];
  int8_t weights_quantized[tflite::testing::simple_weights_size];
  int64_t bias_quantized[tflite::testing::simple_output_size];
  int16_t golden_quantized[tflite::testing::simple_output_size];
  int16_t output_data[tflite::testing::simple_output_size];

  tflite::testing::TestFullyConnectedQuantizedPerChannel(
      tflite::testing::simple_input_dims, tflite::testing::simple_input_data,
      input_quantized, input_scale, input_zero_point,
      tflite::testing::simple_weights_dims,
      tflite::testing::simple_weights_data, weights_quantized, weights_scales,
      weights_zero_points, tflite::testing::simple_bias_dims,
      tflite::testing::simple_bias_data, bias_quantized,
      tflite::testing::simple_golden, golden_quantized,
      tflite::testing::simple_output_dims, output_scale, output_zero_point,
      kTfLiteActNone, output_data);
}

#endif  // !defined(VISION_P6) && !defined(CMSIS_NN)

#endif  // !defined(HEXAGON)

TEST(FullyConnectedTest, SimpleTest4DInputQuantizedInt8) {
  const float input_scale = 1.0f;
  const int input_zero_point = -1;
  const float weights_scale = 1.0f;
  const int weights_zero_point = 0;

  const float output_scale = 0.5f;
  const int output_zero_point = -1;

  int input_dims_4d[] = {4, 1, 1, 2, 10};

  int8_t input_quantized[tflite::testing::simple_input_size];
  int8_t weights_quantized[tflite::testing::simple_weights_size];
  int32_t bias_quantized[tflite::testing::simple_output_size];
  int8_t golden_quantized[tflite::testing::simple_output_size];
  int8_t output_data[tflite::testing::simple_output_size];

  tflite::testing::TestFullyConnectedQuantized(
      input_dims_4d, tflite::testing::simple_input_data, input_quantized,
      input_scale, input_zero_point, tflite::testing::simple_weights_dims,
      tflite::testing::simple_weights_data, weights_quantized, weights_scale,
      weights_zero_point, tflite::testing::simple_bias_dims,
      tflite::testing::simple_bias_data, bias_quantized,
      tflite::testing::simple_golden, golden_quantized,
      tflite::testing::simple_output_dims, output_scale, output_zero_point,
      kTfLiteActNone, output_data);
}

TEST(FullyConnectedTest, SimpleTestQuantizedInt8Relu) {
  const float input_scale = 1.0f;
  const int input_zero_point = -1;
  const float weights_scale = 1.0f;
  const int weights_zero_point = 0;

  const float output_scale = 0.5f;
  const int output_zero_point = -128;

  int8_t input_quantized[tflite::testing::relu_input_size];
  int8_t weights_quantized[tflite::testing::relu_weights_size];
  int32_t bias_quantized[tflite::testing::relu_output_size];
  int8_t golden_quantized[tflite::testing::relu_output_size];
  int8_t output_data[tflite::testing::relu_output_size];

  tflite::testing::TestFullyConnectedQuantized(
      tflite::testing::relu_input_dims, tflite::testing::relu_input_data,
      input_quantized, input_scale, input_zero_point,
      tflite::testing::relu_weights_dims, tflite::testing::relu_weights_data,
      weights_quantized, weights_scale, weights_zero_point,
      tflite::testing::relu_bias_dims, tflite::testing::relu_bias_data,
      bias_quantized, tflite::testing::relu_golden, golden_quantized,
      tflite::testing::relu_output_dims, output_scale, output_zero_point,
      kTfLiteActRelu, output_data);
}

TEST(FullyConnectedTest, SimpleTest4DInput) {
  int input_dims_4d[] = {4, 1, 1, 2, 10};

  float output_data[tflite::testing::simple_output_size];

  tflite::testing::TestFullyConnectedFloat(
      input_dims_4d, tflite::testing::simple_input_data,
      tflite::testing::simple_weights_dims,
      tflite::testing::simple_weights_data, tflite::testing::simple_bias_dims,
      tflite::testing::simple_bias_data, tflite::testing::simple_golden,
      tflite::testing::simple_output_dims, kTfLiteActNone, output_data);
}

TEST(FullyConnectedTest, Representative1x64Input1x16Output) {
  float output_data[tflite::testing::representative_64x16_output_size];

  tflite::testing::TestFullyConnectedFloat(
      tflite::testing::representative_64x16_input_dims,
      tflite::testing::representative_64x16_input_data,
      tflite::testing::representative_64x16_weights_dims,
      tflite::testing::representative_64x16_weights_data,
      tflite::testing::representative_64x16_bias_dims,
      tflite::testing::representative_64x16_bias_data,
      tflite::testing::representative_64x16_golden,
      tflite::testing::representative_64x16_output_dims, kTfLiteActNone,
      output_data);
}

TEST(FullyConnectedTest, Representative1x64Input1x16OutputQuantizedInt8) {
  const float input_scale = 0.051445;
  const int input_zero_point = -128;
  const float weights_scale = 0.005660;
  const int weights_zero_point = 0;

  const float output_scale = 0.069785;
  const int output_zero_point = -9;

  int8_t input_quantized[tflite::testing::representative_64x16_input_size];
  int8_t weights_quantized[tflite::testing::representative_64x16_weights_size];
  int32_t bias_quantized[tflite::testing::representative_64x16_output_size];
  int8_t golden_quantized[tflite::testing::representative_64x16_output_size];
  int8_t output_data[tflite::testing::representative_64x16_output_size];

  tflite::testing::TestFullyConnectedQuantized(
      tflite::testing::representative_64x16_input_dims,
      tflite::testing::representative_64x16_input_data, input_quantized,
      input_scale, input_zero_point,
      tflite::testing::representative_64x16_weights_dims,
      tflite::testing::representative_64x16_weights_data, weights_quantized,
      weights_scale, weights_zero_point,
      tflite::testing::representative_64x16_bias_dims,
      tflite::testing::representative_64x16_bias_data, bias_quantized,
      tflite::testing::representative_64x16_golden, golden_quantized,
      tflite::testing::representative_64x16_output_dims, output_scale,
      output_zero_point, kTfLiteActNone, output_data);
}

TEST(FullyConnectedTest, SimpleTestQuantizedInt8NullBias) {
  const float input_scale = 1.0f;
  const int input_zero_point = -1;
  const float weights_scale = 1.0f;
  const int weights_zero_point = 0;
  const float output_scale = 0.5f;
  const int output_zero_point = -1;

  int8_t input_quantized[tflite::testing::simple_input_size];
  int8_t weights_quantized[tflite::testing::simple_weights_size];
  int8_t golden_quantized[tflite::testing::simple_output_size];
  int8_t output_data[tflite::testing::simple_output_size];

  tflite::testing::TestFullyConnectedQuantized(
      tflite::testing::simple_input_dims, tflite::testing::simple_input_data,
      input_quantized, input_scale, input_zero_point,
      tflite::testing::simple_weights_dims,
      tflite::testing::simple_weights_data, weights_quantized, weights_scale,
      weights_zero_point, nullptr, nullptr, static_cast<int32_t*>(nullptr),
      tflite::testing::simple_golden_null_bias, golden_quantized,
      tflite::testing::simple_output_dims, output_scale, output_zero_point,
      kTfLiteActNone, output_data);
}

// TODO(b/258710417): INT4 isn't currently supported on Hexagon.
#if !defined(HEXAGON)
// This test was created by handcrafting simple_int4_weights_data, and
// simple_golden_null_bias_int4_weights was obtained by running
// TestFullyConnectedQuantized() with int8 quantization, and ensuring that int4
// quantization yields the same outputs.
TEST(FullyConnectedTest, SimpleTestQuantizedInt4Weights) {
  const float input_scale = 1.0f;
  const int input_zero_point = -1;
  const float weights_scale = 1.0f;
  const int weights_zero_point = 0;
  const float output_scale = 0.5f;
  const int output_zero_point = -1;

  int8_t input_quantized[tflite::testing::simple_input_size];
  int8_t weights_quantized[tflite::testing::simple_weights_size];
  int8_t golden_quantized[tflite::testing::simple_output_size];
  int8_t output_data[tflite::testing::simple_output_size];

  tflite::testing::TestFullyConnectedQuantized(
      tflite::testing::simple_input_dims, tflite::testing::simple_input_data,
      input_quantized, input_scale, input_zero_point,
      tflite::testing::simple_weights_dims,
      tflite::testing::simple_int4_weights_data, weights_quantized,
      weights_scale, weights_zero_point, nullptr, nullptr,
      static_cast<int32_t*>(nullptr),
      tflite::testing::simple_golden_null_bias_int4_weights, golden_quantized,
      tflite::testing::simple_output_dims, output_scale, output_zero_point,
      kTfLiteActNone, output_data, kTfLiteInt4);
}
#endif  // !defined(HEXAGON)

// Differential test: for every case in kFcFloatCases, compare the kernel under
// test against the portable reference_ops::FullyConnected over a compact table
// of shapes and params (batch 1 and >1, keep_num_dims, None/Relu/Relu6, with
// and without bias, output depths that exercise CMSIS-NN tiling remainders, and
// exact/inexact data). Inputs, weights and bias are generated procedurally and
// the expected values are computed, not hardcoded.
TEST(FullyConnectedTest, FloatDispatchMatchesReference) {
  static float input_data[tflite::testing::kFcDiffMaxInputElements];
  static float weights_data[tflite::testing::kFcDiffMaxWeightsElements];
  static float bias_data[tflite::testing::kFcDiffMaxBiasElements];
  static float output_data[tflite::testing::kFcDiffMaxOutputElements];
  static float reference_data[tflite::testing::kFcDiffMaxOutputElements];
  for (const auto& test_case : tflite::testing::kFcFloatCases) {
    MicroPrintf("  fully connected float case: %s", test_case.name);
    tflite::testing::TestFcFloatDifferential(test_case, input_data,
                                             weights_data, bias_data,
                                             output_data, reference_data);
  }
}

#if defined(CMSIS_NN) && ARM_NN_ENABLE_F32
TEST(FullyConnectedTest, FloatUnsupportedWeightsFormatFallsBackToReference) {
  static float input_data[tflite::testing::kFcDiffMaxInputElements];
  static float weights_data[tflite::testing::kFcDiffMaxWeightsElements];
  static float bias_data[tflite::testing::kFcDiffMaxBiasElements];
  static float output_data[tflite::testing::kFcDiffMaxOutputElements];
  static float reference_data[tflite::testing::kFcDiffMaxOutputElements];
  // The shuffled weights format is a valid node but unsupported by the
  // CMSIS-NN F32 kernel, so Prepare leaves cmsis_f32_buffer_size at
  // kCmsisFloat32Unsupported. Eval must use the reference kernel even though
  // the eval-time output shape is valid for the reference kernel.
  tflite::testing::TestFcFloatDifferential(
      tflite::testing::kFcFloatCases[1], input_data, weights_data, bias_data,
      output_data, reference_data,
      kTfLiteFullyConnectedWeightsFormatShuffled4x16Int8,
      /*change_output_shape_after_prepare=*/true,
      /*expect_reference_with_eval_shape=*/true);
}

TEST(FullyConnectedTest, FloatSupportedDispatchDoesNotRecheckAtEval) {
  static float input_data[tflite::testing::kFcDiffMaxInputElements];
  static float weights_data[tflite::testing::kFcDiffMaxWeightsElements];
  static float bias_data[tflite::testing::kFcDiffMaxBiasElements];
  static float output_data[tflite::testing::kFcDiffMaxOutputElements];
  static float reference_data[tflite::testing::kFcDiffMaxOutputElements];
  // Prepare stores cmsis_f32_buffer_size = 0 for the supported bufferless F32
  // kernel and leaves buffer_idx at the invalid scratch index. The eval-time
  // rank-5 shape would be rejected by the support predicate; matching the
  // reference for the prepared shape proves Eval uses the Prepare decision
  // and stored buffer size instead of rechecking support or keying off
  // buffer_idx.
  tflite::testing::TestFcFloatDifferential(
      tflite::testing::kFcFloatCases[1], input_data, weights_data, bias_data,
      output_data, reference_data, kTfLiteFullyConnectedWeightsFormatDefault,
      /*change_output_shape_after_prepare=*/true);
}
#endif  // defined(CMSIS_NN) && ARM_NN_ENABLE_F32

TF_LITE_MICRO_TESTS_MAIN
