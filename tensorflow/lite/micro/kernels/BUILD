load("@bazel_skylib//rules:common_settings.bzl", "string_flag")
load(
    "//tensorflow/lite/micro:build_def.bzl",
    "INCOMPATIBLE_WITH_WINDOWS",
    "tflm_cc_library",
    "tflm_cc_test",
    "tflm_copts",
    "tflm_kernel_cc_library",
)
load(
    "//tensorflow/lite/micro:extra_rules.bzl",
    "tflm_kernel_friends",
)
load(
    "//tensorflow/lite/micro/tools/toolchains:platform_suites.bzl",
    "tflm_platform_test_suite",
)

package(
    default_applicable_licenses = ["//:license"],
    licenses = ["notice"],
)

package_group(
    name = "tflite_micro",
    packages = ["//..."],
)

package_group(
    name = "micro_top_level",
    packages = ["//tensorflow/lite/micro"],
)

package_group(
    name = "kernel_friends",
    packages = tflm_kernel_friends(),
)

####################################
# C++ libraries
####################################

tflm_cc_library(
    name = "activation_utils",
    hdrs = ["activation_utils.h"],
    deps = [
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro/kernels/internal:cppmath",
    ],
)

tflm_cc_library(
    name = "circular_buffer_flexbuffers_generated_data",
    srcs = [
        "circular_buffer_flexbuffers_generated_data.cc",
    ],
    hdrs = [
        "circular_buffer_flexbuffers_generated_data.h",
    ],
)

tflm_cc_library(
    name = "conv_test_common",
    srcs = [
        "conv_test_common.cc",
    ],
    hdrs = [
        "conv_test.h",
    ],
    deps = [
        ":kernel_runner",
        ":micro_ops",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_library(
    name = "decode_test_helpers",
    hdrs = [
        "decode_test_helpers.h",
    ],
    deps = [
        ":kernel_runner",
        ":kernel_util",
        ":micro_ops",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_library(
    name = "decompress",
    srcs = [
        "decompress.cc",
        "decompress_common.cc",
    ],
    hdrs = [
        "decompress.h",
    ],
    visibility = [
        ":kernel_friends",
        ":tflite_micro",
    ],
    deps = [
        "//tensorflow/lite/micro:compression",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:micro_compatibility",
        "//tensorflow/lite/micro:micro_log",
        "//tensorflow/lite/micro:micro_profiler",
        "//tensorflow/lite/micro:portable_type_to_tflitetype",
    ],
)

tflm_cc_library(
    name = "detection_postprocess_flexbuffers_generated_data",
    srcs = [
        "detection_postprocess_flexbuffers_generated_data.cc",
    ],
    hdrs = [
        "detection_postprocess_flexbuffers_generated_data.h",
    ],
)

tflm_cc_library(
    name = "kernel_runner",
    srcs = [
        "kernel_runner.cc",
    ],
    hdrs = ["kernel_runner.h"],
    visibility = [
        "//visibility:public",
    ],
    deps = [
        "//tensorflow/lite/micro:fake_micro_context",
        "//tensorflow/lite/micro:micro_allocator",
        "//tensorflow/lite/micro:micro_arena_constants",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:micro_compatibility",
        "//tensorflow/lite/micro:micro_log",
        "//tensorflow/lite/micro:mock_micro_graph",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/arena_allocator:simple_memory_allocator",
    ],
)

tflm_cc_library(
    name = "kernel_util",
    srcs = [
        "kernel_util.cc",
    ],
    hdrs = [
        "kernel_util.h",
        "tflite_kernel_util.h",
    ],
    visibility = [
        ":kernel_friends",
        ":tflite_micro",
    ],
    deps = [
        "//tensorflow/lite/micro:debug_log",
        "//tensorflow/lite/micro:memory_helpers",
        "//tensorflow/lite/micro:micro_arena_constants",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:micro_compatibility",
        "//tensorflow/lite/micro:micro_context",
        "//tensorflow/lite/micro:micro_log",
        "//tensorflow/lite/micro:micro_utils",
        "//tensorflow/lite/micro/kernels/internal:cppmath",
        "//tensorflow/lite/micro/kernels/internal:quantization_util",
        "//tensorflow/lite/micro/kernels/internal:tensor",
        "//tensorflow/lite/micro/kernels/internal:tensor_utils_no_eigen",
        "//tensorflow/lite/micro/kernels/internal:types",
    ],
)

tflm_cc_library(
    name = "op_macros",
    hdrs = [
        "op_macros.h",
    ],
    visibility = ["//visibility:public"],
    deps = [
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:micro_compatibility",
        "//tensorflow/lite/micro:micro_log",
    ],
)

tflm_cc_library(
    name = "padding",
    hdrs = [
        "padding.h",
    ],
    visibility = ["//visibility:public"],
    deps = [
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro/kernels/internal:types",
    ],
)

tflm_cc_library(
    name = "lstm_shared",
    hdrs = [
        "lstm_shared.h",
    ],
    visibility = ["//tensorflow/lite/micro/kernels/testdata:__pkg__"],
    deps = [
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro/kernels/internal:types",
    ],
)

tflm_cc_library(
    name = "lstm_eval_test_lib",
    hdrs = [
        "lstm_eval_test.h",
    ],
    deps = [
        ":kernel_util",
        ":micro_ops",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/kernels/testdata:lstm_test_data",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

XTENSA_HDRS = glob(["xtensa/**/*.h"])

XTENSA_SRCS = glob(["xtensa/**/*.cc"])

tflm_kernel_cc_library(
    name = "micro_ops",
    srcs = [
        "activations.cc",
        "activations_common.cc",
        "add.cc",
        "add_common.cc",
        "add_n.cc",
        "arg_min_max.cc",
        "assign_variable.cc",
        "basic_classifier.cc",
        "batch_matmul.cc",
        "batch_matmul_common.cc",
        "batch_to_space_nd.cc",
        "broadcast_args.cc",
        "broadcast_to.cc",
        "call_once.cc",
        "cast.cc",
        "ceil.cc",
        "circular_buffer.cc",
        "circular_buffer_common.cc",
        "comparisons.cc",
        "comparisons_common.cc",
        "concatenation.cc",
        "conv.cc",
        "conv_common.cc",
        "cumsum.cc",
        "decode.cc",
        "decode_state.cc",
        "decode_state_huffman.cc",
        "decode_state_lut.cc",
        "decode_state_prune.cc",
        "depth_to_space.cc",
        "depthwise_conv.cc",
        "depthwise_conv_common.cc",
        "dequantize.cc",
        "dequantize_common.cc",
        "detection_postprocess.cc",
        "div.cc",
        "dynamic_update_slice.cc",
        "elementwise.cc",
        "elu.cc",
        "embedding_lookup.cc",
        "ethosu.cc",
        "exp.cc",
        "expand_dims.cc",
        "fill.cc",
        "floor.cc",
        "floor_div.cc",
        "floor_mod.cc",
        "fully_connected.cc",
        "fully_connected_common.cc",
        "gather.cc",
        "gather_nd.cc",
        "hard_swish.cc",
        "hard_swish_common.cc",
        "if.cc",
        "l2_pool_2d.cc",
        "l2norm.cc",
        "leaky_relu.cc",
        "leaky_relu_common.cc",
        "log_softmax.cc",
        "logical.cc",
        "logical_common.cc",
        "logistic.cc",
        "logistic_common.cc",
        "lstm_eval.cc",
        "lstm_eval_common.cc",
        "maximum_minimum.cc",
        "mirror_pad.cc",
        "mul.cc",
        "mul_common.cc",
        "neg.cc",
        "neg_common.cc",
        "pack.cc",
        "pad.cc",
        "pad_common.cc",
        "pooling.cc",
        "pooling_common.cc",
        "prelu.cc",
        "prelu_common.cc",
        "quantize.cc",
        "quantize_common.cc",
        "read_variable.cc",
        "reduce.cc",
        "reduce_common.cc",
        "reshape.cc",
        "reshape_common.cc",
        "resize_bilinear.cc",
        "resize_nearest_neighbor.cc",
        "reverse.cc",
        "round.cc",
        "select.cc",
        "shape.cc",
        "slice.cc",
        "softmax.cc",
        "softmax_common.cc",
        "space_to_batch_nd.cc",
        "space_to_depth.cc",
        "split.cc",
        "split_v.cc",
        "squared_difference.cc",
        "squared_difference_common.cc",
        "squeeze.cc",
        "strided_slice.cc",
        "strided_slice_common.cc",
        "sub.cc",
        "sub_common.cc",
        "svdf.cc",
        "svdf_common.cc",
        "tanh.cc",
        "tanh_common.cc",
        "transpose.cc",
        "transpose_common.cc",
        "transpose_conv.cc",
        "unidirectional_sequence_lstm.cc",
        "unpack.cc",
        "var_handle.cc",
        "while.cc",
        "zeros_like.cc",
    ],
    hdrs = [
        "activations.h",
        "add.h",
        "batch_matmul.h",
        "circular_buffer.h",
        "comparisons.h",
        "conv.h",
        "decode_state.h",
        "decode_state_huffman.h",
        "decode_state_lut.h",
        "decode_state_prune.h",
        "depthwise_conv.h",
        "dequantize.h",
        "dynamic_update_slice.h",
        "ethosu.h",
        "fully_connected.h",
        "hard_swish.h",
        "leaky_relu.h",
        "logical.h",
        "logistic.h",
        "lstm_eval.h",
        "lstm_shared.h",
        "maximum_minimum.h",
        "micro_ops.h",
        "mul.h",
        "neg.h",
        "pad.h",
        "pooling.h",
        "prelu.h",
        "quantize.h",
        "reduce.h",
        "reshape.h",
        "softmax.h",
        "squared_difference.h",
        "strided_slice.h",
        "sub.h",
        "svdf.h",
        "tanh.h",
        "transpose.h",
        "transpose_conv.h",
        "unidirectional_sequence_lstm.h",
    ] + select({
        ":xtensa_fusion_f1_default": XTENSA_HDRS,
        ":xtensa_hifi_3_default": XTENSA_HDRS,
        ":xtensa_hifi_3z_default": XTENSA_HDRS,
        ":xtensa_hifi_4_default": XTENSA_HDRS,
        ":xtensa_hifi_5_default": XTENSA_HDRS,
        ":xtensa_vision_p6_default": XTENSA_HDRS,
        "//conditions:default": [],
    }),
    accelerated_srcs = {
        ":cmsis_nn_default": glob(["cmsis_nn/**/*.cc"]),
        ":cmsis_nn_ethos_u_default": glob([
            "cmsis_nn/**/*.cc",
            "ethos_u/**/*.cc",
        ]),
        ":hexagon_default": glob(["hexagon/**/*.cc"]),
        ":xtensa_fusion_f1_default": XTENSA_SRCS,
        ":xtensa_hifi_3_default": XTENSA_SRCS,
        ":xtensa_hifi_3z_default": XTENSA_SRCS,
        ":xtensa_hifi_4_default": XTENSA_SRCS,
        ":xtensa_hifi_5_default": XTENSA_SRCS,
        ":xtensa_vision_p6_default": XTENSA_SRCS,
    },
    copts = tflm_copts() + select({
        ":cmsis_nn_default": ["-DKERNELS_OPTIMIZED_FOR_SPEED"],
        ":cmsis_nn_ethos_u_default": ["-DKERNELS_OPTIMIZED_FOR_SPEED"],
        "//conditions:default": [],
    }),
    linkopts = select({
        ":xtensa_hifi_5_default": ["-Wl,--orphan-handling=place"],
        "//conditions:default": [],
    }),
    visibility = [
        # Public visibility to allow application code to select kernel variants.
        "//visibility:public",
    ],
    deps = [
        ":activation_utils",
        ":kernel_util",
        ":op_macros",
        "//signal/micro/kernels:register_signal_ops",
        "//tensorflow/lite/micro:flatbuffer_utils",
        "//tensorflow/lite/micro:memory_helpers",
        "//tensorflow/lite/micro:micro_arena_constants",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:micro_compatibility",
        "//tensorflow/lite/micro:micro_graph",
        "//tensorflow/lite/micro:micro_log",
        "//tensorflow/lite/micro:micro_profiler",
        "//tensorflow/lite/micro:micro_profiler_interface",
        "//tensorflow/lite/micro:micro_resource_variable",
        "//tensorflow/lite/micro:micro_utils",
        "//tensorflow/lite/micro/kernels:padding",
        "//tensorflow/lite/micro/kernels/internal:common",
        "//tensorflow/lite/micro/kernels/internal:cppmath",
        "//tensorflow/lite/micro/kernels/internal:quantization_util",
        "//tensorflow/lite/micro/kernels/internal:reference_base",
        "//tensorflow/lite/micro/kernels/internal:tensor",
        "//tensorflow/lite/micro/kernels/internal:tensor_utils_no_eigen",
        "//tensorflow/lite/micro/kernels/internal:types",
        "//third_party/flatbuffers:runtime_cc",
    ] + select({
        ":cmsis_nn_default": [":cmsis_nn_dep"],
        ":cmsis_nn_ethos_u_default": [
            ":cmsis_nn_dep",
            ":ethos_u_dep",
        ],
        ":hexagon_default": [
            ":hexagon_tflm_core_dep",
            "//third_party/tflite_micro_hexagon:hexagon_translation",
        ],
        ":xtensa_fusion_f1_default": [":xtensa_nnlib_hifi4_dep"],
        ":xtensa_hifi_3_default": [":xtensa_nnlib_hifi4_dep"],
        ":xtensa_hifi_3z_default": [":xtensa_nnlib_hifi4_dep"],
        ":xtensa_hifi_4_default": [":xtensa_nnlib_hifi4_dep"],
        ":xtensa_hifi_5_default": [":xtensa_nnlib_hifi5_dep"],
        ":xtensa_vision_p6_default": [":xtensa_vision_p6_dep"],
        "//conditions:default": [],
    }),
)

####################################
# C++ tests
####################################

tflm_cc_test(
    name = "activations_test",
    srcs = [
        "activations_test.cc",
    ],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "add_n_test",
    srcs = [
        "add_n_test.cc",
    ],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:debug_log",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "add_test",
    srcs = [
        "add_test.cc",
    ],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "arg_min_max_test",
    srcs = [
        "arg_min_max_test.cc",
    ],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "basic_classifier_test",
    srcs = [
        "basic_classifier_test.cc",
    ],
    deps = [
        ":kernel_runner",
        ":micro_ops",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:micro_utils",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "batch_matmul_test",
    srcs = [
        "batch_matmul_test.cc",
    ],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "batch_to_space_nd_test",
    srcs = [
        "batch_to_space_nd_test.cc",
    ],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "broadcast_args_test",
    srcs = [
        "broadcast_args_test.cc",
    ],
    target_compatible_with = INCOMPATIBLE_WITH_WINDOWS,
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:micro_arena_constants",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:micro_utils",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "broadcast_to_test",
    srcs = [
        "broadcast_to_test.cc",
    ],
    target_compatible_with = INCOMPATIBLE_WITH_WINDOWS,
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:micro_utils",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "call_once_test",
    srcs = ["call_once_test.cc"],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:micro_framework",
        "//tensorflow/lite/micro:mock_micro_graph",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "cast_test",
    srcs = ["cast_test.cc"],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:debug_log",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "ceil_test",
    srcs = [
        "ceil_test.cc",
    ],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "circular_buffer_test",
    srcs = [
        "circular_buffer_test.cc",
    ],
    deps = [
        "circular_buffer_flexbuffers_generated_data",
        ":kernel_runner",
        ":micro_ops",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "comparisons_test",
    srcs = [
        "comparisons_test.cc",
    ],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "concatenation_test",
    srcs = [
        "concatenation_test.cc",
    ],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "conv_test",
    srcs = [
        "conv_test.cc",
    ],
    deps = [
        ":conv_test_common",
        ":kernel_runner",
        "//tensorflow/lite/micro:micro_arena_constants",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:micro_utils",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/kernels/testdata:conv_test_data",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "cumsum_test",
    srcs = [
        "cumsum_test.cc",
    ],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:debug_log",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "decode_state_huffman_test",
    srcs = [
        "decode_state_huffman_test.cc",
    ],
    deps = [
        ":decode_test_helpers",
        ":kernel_runner",
        ":micro_ops",
        "//tensorflow/lite/micro:debug_log",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "decode_state_lut_test",
    srcs = [
        "decode_state_lut_test.cc",
    ],
    deps = [
        ":decode_test_helpers",
        ":kernel_runner",
        "//tensorflow/lite/micro:debug_log",
        "//tensorflow/lite/micro:micro_arena_constants",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:micro_compatibility",
        "//tensorflow/lite/micro:micro_log",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "decode_state_prune_test",
    srcs = [
        "decode_state_prune_test.cc",
    ],
    deps = [
        ":decode_test_helpers",
        ":kernel_runner",
        ":micro_ops",
        "//tensorflow/lite/micro:debug_log",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "decode_test",
    srcs = [
        "decode_test.cc",
    ],
    deps = [
        ":decode_test_helpers",
        ":kernel_runner",
        ":micro_ops",
        "//tensorflow/lite/micro:debug_log",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "decompress_test",
    srcs = [
        "decompress_test.cc",
    ],
    tags = [
        "nobuilder",
        "notap",
    ],
    target_compatible_with = select({
        "//:with_compression_enabled": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":decompress",
        "//tensorflow/lite/micro:micro_arena_constants",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:micro_log",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "depth_to_space_test",
    srcs = [
        "depth_to_space_test.cc",
    ],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:debug_log",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "depthwise_conv_test",
    srcs = [
        "depthwise_conv_test.cc",
    ],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:micro_arena_constants",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/kernels/internal:tensor",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "dequantize_test",
    srcs = [
        "dequantize_test.cc",
    ],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "detection_postprocess_test",
    srcs = [
        "detection_postprocess_test.cc",
    ],
    deps = [
        ":detection_postprocess_flexbuffers_generated_data",
        ":kernel_runner",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/kernels/internal:tensor",
        "//tensorflow/lite/micro/testing:micro_test",
        "//third_party/flatbuffers:runtime_cc",
    ],
)

tflm_cc_test(
    name = "div_test",
    srcs = [
        "div_test.cc",
    ],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "dynamic_update_slice_test",
    srcs = [
        "dynamic_update_slice_test.cc",
    ],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:debug_log",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:micro_utils",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "elementwise_test",
    srcs = ["elementwise_test.cc"],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:debug_log",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "elu_test",
    srcs = [
        "elu_test.cc",
    ],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:debug_log",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "embedding_lookup_test",
    srcs = [
        "embedding_lookup_test.cc",
    ],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:debug_log",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "ethos_u_test",
    srcs = [
        "ethos_u_test.cc",
    ],
    deps = [
        "//tensorflow/lite/micro:micro_framework",
        "//tensorflow/lite/micro:micro_log",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro/models:person_detect_vela_model_data",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "exp_test",
    srcs = ["exp_test.cc"],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:debug_log",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "expand_dims_test",
    srcs = ["expand_dims_test.cc"],
    target_compatible_with = INCOMPATIBLE_WITH_WINDOWS,
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:debug_log",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "fill_test",
    srcs = [
        "fill_test.cc",
    ],
    target_compatible_with = INCOMPATIBLE_WITH_WINDOWS,
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:micro_utils",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "floor_div_test",
    srcs = ["floor_div_test.cc"],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:debug_log",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "floor_mod_test",
    srcs = ["floor_mod_test.cc"],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:debug_log",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "floor_test",
    srcs = [
        "floor_test.cc",
    ],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "fully_connected_test",
    srcs = [
        "fully_connected_test.cc",
    ],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:micro_arena_constants",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:micro_utils",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "gather_test",
    srcs = [
        "gather_test.cc",
    ],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:micro_utils",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "gather_nd_test",
    srcs = [
        "gather_nd_test.cc",
    ],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:micro_utils",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "hard_swish_test",
    srcs = ["hard_swish_test.cc"],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "if_test",
    srcs = ["if_test.cc"],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:micro_arena_constants",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:micro_framework",
        "//tensorflow/lite/micro:mock_micro_graph",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "l2norm_test",
    srcs = [
        "l2norm_test.cc",
    ],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "l2_pool_2d_test",
    srcs = [
        "l2_pool_2d_test.cc",
    ],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:debug_log",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "leaky_relu_test",
    srcs = [
        "leaky_relu_test.cc",
    ],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:debug_log",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "logical_test",
    srcs = [
        "logical_test.cc",
    ],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "logistic_test",
    srcs = [
        "logistic_test.cc",
    ],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "log_softmax_test",
    srcs = [
        "log_softmax_test.cc",
    ],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:debug_log",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "lstm_eval_test",
    srcs = [
        "lstm_eval_test.cc",
    ],
    target_compatible_with = INCOMPATIBLE_WITH_WINDOWS,
    deps = [
        ":lstm_eval_test_lib",
        ":micro_ops",
        "//tensorflow/lite/micro:debug_log",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/kernels/testdata:lstm_test_data",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "maximum_minimum_test",
    srcs = [
        "maximum_minimum_test.cc",
    ],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "mirror_pad_test",
    srcs = [
        "mirror_pad_test.cc",
    ],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "mul_test",
    srcs = [
        "mul_test.cc",
    ],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "neg_test",
    srcs = [
        "neg_test.cc",
    ],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "pack_test",
    srcs = [
        "pack_test.cc",
    ],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:debug_log",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "pad_test",
    srcs = [
        "pad_test.cc",
    ],
    tags = [
        "noasan",
        "nomsan",  # TODO(b/175133159): currently failing with asan and msan
    ],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "pooling_test",
    srcs = [
        "pooling_test.cc",
    ],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:micro_arena_constants",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "prelu_test",
    srcs = [
        "prelu_test.cc",
    ],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "quantization_util_test",
    srcs = [
        "quantization_util_test.cc",
    ],
    deps = [
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro/kernels/internal:quantization_util",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "quantize_test",
    srcs = [
        "quantize_test.cc",
    ],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "reduce_test",
    srcs = [
        "reduce_test.cc",
    ],
    deps = [
        ":kernel_runner",
        ":micro_ops",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "reshape_test",
    srcs = [
        "reshape_test.cc",
    ],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:micro_arena_constants",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:micro_utils",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/kernels/internal:tensor",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "resize_bilinear_test",
    srcs = [
        "resize_bilinear_test.cc",
    ],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "resize_nearest_neighbor_test",
    srcs = [
        "resize_nearest_neighbor_test.cc",
    ],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "reverse_test",
    srcs = [
        "reverse_test.cc",
    ],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "round_test",
    srcs = [
        "round_test.cc",
    ],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "select_test",
    srcs = [
        "select_test.cc",
    ],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "shape_test",
    srcs = ["shape_test.cc"],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "slice_test",
    srcs = ["slice_test.cc"],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "softmax_test",
    srcs = [
        "softmax_test.cc",
    ],
    deps = [
        ":kernel_runner",
        ":micro_ops",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "space_to_batch_nd_test",
    srcs = [
        "space_to_batch_nd_test.cc",
    ],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:micro_utils",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "space_to_depth_test",
    srcs = [
        "space_to_depth_test.cc",
    ],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:debug_log",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:micro_utils",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "split_test",
    srcs = [
        "split_test.cc",
    ],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:debug_log",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "split_v_test",
    srcs = [
        "split_v_test.cc",
    ],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:debug_log",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "squared_difference_test",
    srcs = [
        "squared_difference_test.cc",
    ],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:micro_utils",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/kernels/internal:quantization_util",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "squeeze_test",
    srcs = ["squeeze_test.cc"],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "strided_slice_test",
    srcs = [
        "strided_slice_test.cc",
    ],
    deps = [
        ":kernel_runner",
        ":micro_ops",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "sub_test",
    srcs = [
        "sub_test.cc",
    ],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "svdf_test",
    srcs = [
        "svdf_test.cc",
    ],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "tanh_test",
    srcs = ["tanh_test.cc"],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "transpose_test",
    srcs = ["transpose_test.cc"],
    deps = [
        ":kernel_runner",
        ":micro_ops",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:micro_utils",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/kernels/internal:reference_base",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "transpose_conv_test",
    srcs = [
        "transpose_conv_test.cc",
    ],
    deps = [
        ":kernel_runner",
        ":micro_ops",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:micro_utils",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "unidirectional_sequence_lstm_test",
    srcs = [
        "unidirectional_sequence_lstm_test.cc",
    ],
    target_compatible_with = INCOMPATIBLE_WITH_WINDOWS,
    deps = [
        ":kernel_runner",
        ":lstm_eval_test_lib",
        ":micro_ops",
        "//tensorflow/lite/micro:debug_log",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:micro_utils",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/kernels/internal:tensor_utils_no_eigen",
        "//tensorflow/lite/micro/kernels/internal:types",
        "//tensorflow/lite/micro/kernels/testdata:lstm_test_data",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "unpack_test",
    srcs = [
        "unpack_test.cc",
    ],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:debug_log",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "while_test",
    srcs = [
        "while_test.cc",
    ],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:debug_log",
        "//tensorflow/lite/micro:micro_arena_constants",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:micro_framework",
        "//tensorflow/lite/micro:mock_micro_graph",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "zeros_like_test",
    srcs = ["zeros_like_test.cc"],
    deps = [
        ":kernel_runner",
        "//tensorflow/lite/micro:debug_log",
        "//tensorflow/lite/micro:micro_common",
        "//tensorflow/lite/micro:op_resolvers",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

KERNEL_SMOKE_TEST_TARGETS = [
    ":add_test",
    ":conv_test",
    ":depthwise_conv_test",
    ":fully_connected_test",
    ":mul_test",
    ":pooling_test",
    ":softmax_test",
    ":svdf_test",
    ":transpose_conv_test",
    ":unidirectional_sequence_lstm_test",
]

test_suite(
    name = "kernel_smoke_tests",
    tests = KERNEL_SMOKE_TEST_TARGETS,
    visibility = ["//visibility:public"],
)

tflm_platform_test_suite(
    name = "kernel",
    exclude_targets = [
        ":decompress_test",
    ],
    extra_target_profiles = {
        ":decompress_test": "compression",
    },
    profiles = [
        "compression",
        "corstone300",
        "cortex_m4",
        "cortex_m55",
        "hexagon",
        "xtensa_hifi3z",
        "xtensa_hifi4",
        "xtensa_hifi5",
    ],
    smoke_profiles = [
        "corstone300",
        "cortex_m0",
        "xtensa_fusion_f1",
        "xtensa_hifi3z",
        "xtensa_hifi4",
        "xtensa_hifi5",
        "xtensa_vision_p6",
    ],
    smoke_targets = KERNEL_SMOKE_TEST_TARGETS,
    visibility = ["//visibility:public"],
)

####################################
# Bazel config settings.
####################################

# Command line flag to select which set of optimized kernels to use.
# Each value should have a `config_setting` which is selected on in the
# `micro_ops` target to pickup optimized kernel sources. An empty value
# indicates only reference kernels should be used.
string_flag(
    name = "optimized_kernels",
    build_setting_default = "",
    values = [
        "",
        "cmsis_nn",
        "cmsis_nn_ethos_u",
        "xtensa_fusion_f1",
        "xtensa_hifi_3",
        "xtensa_hifi_3z",
        "xtensa_hifi_4",
        "xtensa_hifi_5",
        "xtensa_vision_p6",
        "hexagon",
    ],
    visibility = ["//visibility:public"],
)

config_setting(
    name = "cmsis_nn_default",
    flag_values = {
        ":optimized_kernels": "cmsis_nn",
    },
    visibility = ["//visibility:public"],
)

config_setting(
    name = "hexagon_default",
    flag_values = {
        ":optimized_kernels": "hexagon",
    },
    visibility = ["//visibility:public"],
)

config_setting(
    name = "cmsis_nn_ethos_u_default",
    flag_values = {
        ":optimized_kernels": "cmsis_nn_ethos_u",
    },
    visibility = ["//visibility:public"],
)

label_flag(
    name = "cmsis_nn_dep",
    build_setting_default = ":empty",
    visibility = ["//visibility:public"],
)

label_flag(
    name = "ethos_u_dep",
    build_setting_default = ":empty",
    visibility = ["//visibility:public"],
)

label_flag(
    name = "xtensa_nnlib_hifi4_dep",
    build_setting_default = ":empty",
    visibility = ["//visibility:public"],
)

label_flag(
    name = "xtensa_nnlib_hifi5_dep",
    build_setting_default = ":empty",
    visibility = ["//visibility:public"],
)

label_flag(
    name = "xtensa_vision_p6_dep",
    build_setting_default = ":empty",
    visibility = ["//visibility:public"],
)

label_flag(
    name = "hexagon_tflm_core_dep",
    build_setting_default = ":empty",
    visibility = ["//visibility:public"],
)

tflm_cc_library(
    name = "empty",
    visibility = ["//visibility:public"],
)

config_setting(
    name = "xtensa_fusion_f1_default",
    flag_values = {
        ":optimized_kernels": "xtensa_fusion_f1",
    },
    visibility = ["//visibility:public"],
)

config_setting(
    name = "xtensa_hifi_3_default",
    flag_values = {
        ":optimized_kernels": "xtensa_hifi_3",
    },
    visibility = ["//visibility:public"],
)

config_setting(
    name = "xtensa_hifi_3z_default",
    flag_values = {
        ":optimized_kernels": "xtensa_hifi_3z",
    },
    visibility = ["//visibility:public"],
)

config_setting(
    name = "xtensa_hifi_4_default",
    flag_values = {
        ":optimized_kernels": "xtensa_hifi_4",
    },
    visibility = ["//visibility:public"],
)

config_setting(
    name = "xtensa_hifi_5_default",
    flag_values = {
        ":optimized_kernels": "xtensa_hifi_5",
    },
    visibility = ["//visibility:public"],
)

config_setting(
    name = "xtensa_vision_p6_default",
    flag_values = {
        ":optimized_kernels": "xtensa_vision_p6",
    },
    visibility = ["//visibility:public"],
)
