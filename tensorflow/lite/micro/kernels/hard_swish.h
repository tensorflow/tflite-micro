/* Copyright 2021 The TensorFlow Authors. All Rights Reserved.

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

#ifndef TENSORFLOW_LITE_MICRO_KERNELS_HARD_SWISH_H_
#define TENSORFLOW_LITE_MICRO_KERNELS_HARD_SWISH_H_

#include <cstddef>

#include "tensorflow/lite/micro/builtin_op_data.h"
#include "tensorflow/lite/micro/kernels/internal/types.h"
#include "tensorflow/lite/micro/micro_common.h"

namespace tflite {
namespace micro {

inline constexpr int kHardSwishInputTensor = 0;
inline constexpr int kHardSwishOutputTensor = 0;

void* HardSwishInitReference(TfLiteContext* context, const char* buffer,
                             size_t length);

TfLiteStatus HardSwishPrepareReference(TfLiteContext* context,
                                       TfLiteNode* node);

template <typename T>
void HardSwishEvalReference(const HardSwishParams& params,
                            const TfLiteEvalTensor* input,
                            TfLiteEvalTensor* output);

}  // namespace micro
}  // namespace tflite

#endif  // TENSORFLOW_LITE_MICRO_KERNELS_HARD_SWISH_H_
