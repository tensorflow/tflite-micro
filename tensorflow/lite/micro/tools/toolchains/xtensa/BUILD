# Copyright 2026 The TensorFlow Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

load("@rules_cc//cc:cc_test.bzl", "cc_test")
load(
    "//tensorflow/lite/micro/tools/toolchains:env.bzl",
    "XTENSA_CONSTRAINTS",
    "tflm_sh_runner",
    "tflm_xtensa_runner_data",
    "tflm_xtensa_toolchains",
)
load(
    "//tensorflow/lite/micro/tools/toolchains:platform_suites.bzl",
    "tflm_platform_target",
)

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = ["//visibility:public"],
)

CORES = {
    "fusion_f1": {
        "arch_def": "-DHIFI3",
        "core": "XRC_FusionF1_All_cache",
    },
    "hifi3z": {
        "arch_def": "-DHIFI3",
        "core": "hifi3z_ss_spfpu_7",
    },
    "hifi4": {
        "arch_def": "-DHIFI4",
        "core": "hifi4_ss_spfpu_7",
    },
    "hifi5": {
        "arch_def": "-DHIFI5",
        "core": "hifi5s_ss_sphpdpfpu_nn7",
    },
    "hifimini": {
        "arch_def": "-DHIFIMINI",
        "core": "mini1m1m_RG",
    },
    "vision_p6": {
        "arch_def": "-DVISION_P6",
        "core": "visionp6_ao_bm",
    },
}

tflm_xtensa_toolchains(cores = CORES)

[
    tflm_sh_runner(
        name = "run_%s" % name,
        srcs = ["run_xtensa.sh"],
        data = tflm_xtensa_runner_data(core = name),
    )
    for name in CORES.keys()
]

cc_test(
    name = "smoke_test",
    srcs = ["test_smoke.cc"],
    tags = [
        "manual",
        "notap",
    ],
    target_compatible_with = XTENSA_CONSTRAINTS,
)

[
    tflm_platform_target(
        name = "smoke_test_xtensa_%s" % name,
        profile = "xtensa_%s" % name,
        target = ":smoke_test",
    )
    for name in CORES.keys()
]
