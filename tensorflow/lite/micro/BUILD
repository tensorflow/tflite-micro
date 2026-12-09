load("@bazel_skylib//:bzl_library.bzl", "bzl_library")
load(
    "//tensorflow/lite/micro:build_def.bzl",
    "tflm_cc_library",
    "tflm_cc_test",
    "tflm_copts",
)
load(
    "//tensorflow/lite/micro/tools/toolchains:platform_suites.bzl",
    "tflm_platform_test_suite",
)

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = ["//visibility:public"],
    licenses = ["notice"],
)

package_group(
    name = "micro",
    packages = ["//tensorflow/lite/micro/..."],
)

tflm_cc_library(
    name = "micro_compatibility",
    hdrs = [
        "compatibility.h",
    ],
    deps = [
        ":micro_log",
    ],
)

tflm_cc_library(
    name = "flatbuffer_conversions",
    srcs = [
        "flatbuffer_conversions.cc",
    ],
    hdrs = [
        "flatbuffer_conversions.h",
    ],
    deps = [
        ":micro_common",
        ":micro_compatibility",
        ":micro_log",
        "//tensorflow/lite/micro/schema:schema_fbs",
        "//third_party/flatbuffers:runtime_cc",
    ],
)

tflm_cc_library(
    name = "portable_type_to_tflitetype",
    hdrs = [
        "portable_type_to_tflitetype.h",
    ],
    deps = [
        ":micro_common",
    ],
)

tflm_cc_library(
    name = "compression",
    hdrs = [
        "compression.h",
    ],
    deps = [
        ":micro_common",
    ],
)

tflm_cc_library(
    # TODO(b/187093492): Rename to micro_interpreter.
    name = "micro_framework",
    srcs = [
        "micro_interpreter.cc",
    ],
    hdrs = [
        "micro_interpreter.h",
    ],
    deps = [
        ":flatbuffer_conversions",
        ":flatbuffer_utils",
        ":memory_helpers",
        ":micro_allocator",
        ":micro_common",
        ":micro_interpreter_context",
        ":micro_interpreter_graph",
        ":micro_log",
        ":micro_profiler_interface",
        ":op_resolvers",
        ":portable_type_to_tflitetype",
        "//tensorflow/lite/micro/kernels/internal:tensor",
        "//tensorflow/lite/micro/schema:schema_fbs",
        "//third_party/flatbuffers:runtime_cc",
    ],
)

tflm_cc_library(
    name = "micro_context",
    srcs = [
        "micro_context.cc",
    ],
    hdrs = [
        "micro_context.h",
    ],
    deps = [
        ":compression",
        ":memory_helpers",
        ":micro_common",
        ":micro_compatibility",
        ":micro_graph",
        ":micro_log",
        ":micro_profiler",
        ":micro_profiler_interface",
        ":micro_utils",
        ":portable_type_to_tflitetype",
        "//tensorflow/lite/micro/kernels:decompress",
    ],
)

tflm_cc_library(
    name = "micro_interpreter_context",
    srcs = [
        "micro_interpreter_context.cc",
    ],
    hdrs = [
        "micro_interpreter_context.h",
    ],
    deps = [
        ":memory_helpers",
        ":micro_allocator",
        ":micro_arena_constants",
        ":micro_common",
        ":micro_compatibility",
        ":micro_context",
        ":micro_interpreter_graph",
        ":micro_log",
        ":micro_profiler_interface",
        ":micro_utils",
    ],
)

tflm_cc_library(
    name = "micro_common",
    srcs = [
        "micro_common.cc",
    ],
    hdrs = [
        "builtin_op_data.h",
        "compression.h",
        "micro_common.h",
        "micro_context.h",
        "micro_graph.h",
    ],
    deps = [
        ":micro_compatibility",
        ":micro_log",
        ":micro_profiler_interface",
    ],
)

tflm_cc_library(
    name = "builtin_op_data",
    hdrs = [
        "builtin_op_data.h",
    ],
    deps = [
        ":micro_common",
    ],
)

tflm_cc_library(
    name = "fake_micro_context",
    srcs = [
        "fake_micro_context.cc",
    ],
    hdrs = [
        "fake_micro_context.h",
    ],
    deps = [
        ":memory_helpers",
        ":micro_arena_constants",
        ":micro_common",
        ":micro_compatibility",
        ":micro_context",
        ":micro_log",
        ":mock_micro_graph",
        "//tensorflow/lite/micro/arena_allocator:simple_memory_allocator",
    ],
)

tflm_cc_library(
    name = "micro_graph",
    hdrs = ["micro_graph.h"],
    deps = [
        ":micro_common",
        ":micro_compatibility",
        ":micro_resource_variable",
    ],
)

tflm_cc_library(
    name = "micro_interpreter_graph",
    srcs = ["micro_interpreter_graph.cc"],
    hdrs = ["micro_interpreter_graph.h"],
    deps = [
        ":flatbuffer_utils",
        ":memory_helpers",
        ":micro_allocator",
        ":micro_common",
        ":micro_compatibility",
        ":micro_context",
        ":micro_graph",
        ":micro_log",
        ":micro_profiler",
        ":micro_profiler_interface",
        ":micro_resource_variable",
        "//third_party/flatbuffers:runtime_cc",
    ],
)

tflm_cc_library(
    name = "mock_micro_graph",
    srcs = ["mock_micro_graph.cc"],
    hdrs = ["mock_micro_graph.h"],
    deps = [
        ":micro_allocator",
        ":micro_common",
        ":micro_graph",
        ":test_helpers",
    ],
)

tflm_cc_library(
    name = "micro_allocator",
    srcs = [
        "micro_allocation_info.cc",
        "micro_allocator.cc",
    ],
    hdrs = [
        "micro_allocation_info.h",
        "micro_allocator.h",
    ],
    deps = [
        ":compression",
        ":flatbuffer_conversions",
        ":flatbuffer_utils",
        ":memory_helpers",
        ":micro_arena_constants",
        ":micro_common",
        ":micro_compatibility",
        ":micro_log",
        "//tensorflow/lite/micro/arena_allocator:ibuffer_allocator",
        "//tensorflow/lite/micro/arena_allocator:non_persistent_arena_buffer_allocator",
        "//tensorflow/lite/micro/arena_allocator:persistent_arena_buffer_allocator",
        "//tensorflow/lite/micro/arena_allocator:simple_memory_allocator",
        "//tensorflow/lite/micro/compression:metadata_cc",
        "//tensorflow/lite/micro/memory_planner:greedy_memory_planner",
        "//tensorflow/lite/micro/memory_planner:linear_memory_planner",
        "//tensorflow/lite/micro/memory_planner:micro_memory_planner",
        "//third_party/flatbuffers:runtime_cc",
    ],
)

tflm_cc_library(
    name = "micro_arena_constants",
    hdrs = [
        "micro_arena_constants.h",
    ],
    deps = [],
)

tflm_cc_library(
    name = "flatbuffer_utils",
    srcs = ["flatbuffer_utils.cc"],
    hdrs = ["flatbuffer_utils.h"],
    deps = [
        ":micro_common",
        ":micro_compatibility",
        "//tensorflow/lite/micro/schema:schema_fbs",
        "//third_party/flatbuffers:runtime_cc",
    ],
)

tflm_cc_library(
    name = "memory_helpers",
    srcs = ["memory_helpers.cc"],
    hdrs = ["memory_helpers.h"],
    deps = [
        ":flatbuffer_conversions",
        ":micro_common",
        ":micro_compatibility",
        "//tensorflow/lite/micro/kernels/internal:tensor",
        "//tensorflow/lite/micro/schema:schema_fbs",
        "//third_party/flatbuffers:runtime_cc",
    ],
)

tflm_cc_library(
    name = "test_helpers",
    srcs = [
        "test_helper_custom_ops.cc",
        "test_helpers.cc",
    ],
    hdrs = [
        "test_helper_custom_ops.h",
        "test_helpers.h",
    ],
    deps = [
        ":compression",
        ":memory_helpers",
        ":micro_arena_constants",
        ":micro_common",
        ":micro_compatibility",
        ":micro_log",
        ":micro_utils",
        ":op_resolvers",
        ":portable_type_to_tflitetype",
        "//tensorflow/lite/micro/compression:metadata_cc",
        "//tensorflow/lite/micro/kernels:kernel_util",
        "//tensorflow/lite/micro/kernels/internal:tensor",
        "//third_party/flatbuffers:runtime_cc",
    ],
)

tflm_cc_library(
    name = "op_resolvers",
    srcs = [
        "micro_op_resolver.cc",
    ],
    hdrs = [
        "micro_mutable_op_resolver.h",
        "micro_op_resolver.h",
    ],
    deps = [
        ":flatbuffer_conversions",
        ":flatbuffer_utils",
        ":micro_common",
        ":micro_compatibility",
        ":micro_log",
        "//signal/micro/kernels:register_signal_ops",
        "//tensorflow/lite/micro/kernels:micro_ops",
    ],
)

tflm_cc_library(
    name = "debug_log",
    srcs = [
        "debug_log.cc",
    ],
    hdrs = [
        "debug_log.h",
    ],
)

tflm_cc_library(
    name = "micro_log",
    srcs = [
        "micro_log.cc",
    ],
    hdrs = [
        "micro_log.h",
    ],
    deps = [
        ":debug_log",
    ],
)

tflm_cc_library(
    name = "micro_resource_variable",
    srcs = [
        "micro_resource_variable.cc",
    ],
    hdrs = [
        "micro_resource_variable.h",
    ],
    deps = [
        ":memory_helpers",
        ":micro_allocator",
        ":micro_common",
        ":micro_compatibility",
        ":micro_log",
        ":micro_utils",
    ],
)

tflm_cc_library(
    name = "micro_time",
    srcs = [
        "micro_time.cc",
    ],
    hdrs = [
        "micro_time.h",
    ],
    copts = tflm_copts() + ["-DTF_LITE_USE_CTIME"],
    deps = [
        ":bsp",
        ":micro_common",
    ],
)

tflm_cc_library(
    name = "micro_profiler_interface",
    hdrs = [
        "micro_profiler_interface.h",
    ],
)

tflm_cc_library(
    name = "micro_profiler",
    srcs = [
        "micro_profiler.cc",
    ],
    hdrs = [
        "micro_profiler.h",
    ],
    deps = [
        ":micro_compatibility",
        ":micro_log",
        ":micro_profiler_interface",
        ":micro_time",
    ],
)

tflm_cc_library(
    name = "micro_utils",
    srcs = [
        "micro_utils.cc",
    ],
    hdrs = [
        "micro_utils.h",
    ],
    deps = [
        ":memory_helpers",
        ":micro_common",
        ":micro_compatibility",
        ":micro_log",
    ],
)

tflm_cc_library(
    name = "recording_allocators",
    srcs = [
        "recording_micro_allocator.cc",
    ],
    hdrs = [
        "recording_micro_allocator.h",
        "recording_micro_interpreter.h",
    ],
    deps = [
        ":memory_helpers",
        ":micro_allocator",
        ":micro_compatibility",
        ":micro_framework",
        ":micro_log",
        ":micro_profiler_interface",
        "//tensorflow/lite/micro/arena_allocator:recording_simple_memory_allocator",
        "//tensorflow/lite/micro/memory_planner:greedy_memory_planner",
    ],
)

tflm_cc_library(
    name = "span",
    hdrs = ["span.h"],
)

tflm_cc_library(
    name = "static_vector",
    hdrs = ["static_vector.h"],
    deps = [
        ":micro_compatibility",
    ],
)

tflm_cc_library(name = "empty")

label_flag(
    name = "bsp",
    build_setting_default = ":empty",
    visibility = ["//visibility:public"],
)

tflm_cc_library(
    name = "system_setup",
    srcs = [
        "system_setup.cc",
    ],
    hdrs = [
        "system_setup.h",
    ],
    deps = [
        ":bsp",
    ],
)

tflm_cc_library(
    name = "hexdump",
    srcs = [
        "hexdump.cc",
    ],
    hdrs = [
        "hexdump.h",
    ],
    deps = [
        ":micro_log",
        ":span",
        ":static_vector",
    ],
)

tflm_cc_test(
    name = "micro_log_test",
    srcs = [
        "micro_log_test.cc",
    ],
    deps = [
        ":micro_log",
        ":system_setup",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "micro_mutable_op_resolver_test",
    srcs = [
        "micro_mutable_op_resolver_test.cc",
    ],
    deps = [
        ":micro_framework",
        ":op_resolvers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "micro_interpreter_context_test",
    srcs = [
        "micro_interpreter_context_test.cc",
    ],
    deps = [
        ":micro_allocator",
        ":micro_arena_constants",
        ":micro_interpreter_context",
        ":micro_interpreter_graph",
        ":test_helpers",
        "//tensorflow/lite/micro/kernels:micro_ops",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "fake_micro_context_test",
    srcs = [
        "fake_micro_context_test.cc",
    ],
    deps = [
        ":fake_micro_context",
        ":micro_allocator",
        ":micro_arena_constants",
        ":mock_micro_graph",
        ":test_helpers",
        "//tensorflow/lite/micro/arena_allocator:simple_memory_allocator",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "micro_interpreter_graph_test",
    srcs = [
        "micro_interpreter_graph_test.cc",
    ],
    deps = [
        ":memory_helpers",
        ":micro_allocator",
        ":micro_framework",
        ":micro_interpreter_graph",
        ":test_helpers",
        "//tensorflow/lite/micro/kernels:kernel_util",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "micro_interpreter_test",
    srcs = [
        "micro_interpreter_test.cc",
    ],
    deps = [
        ":micro_arena_constants",
        ":micro_compatibility",
        ":micro_framework",
        ":micro_profiler_interface",
        ":micro_utils",
        ":op_resolvers",
        ":recording_allocators",
        ":test_helpers",
        "//tensorflow/lite/micro/arena_allocator:recording_simple_memory_allocator",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "micro_allocator_test",
    srcs = [
        "micro_allocator_test.cc",
    ],
    deps = [
        ":memory_helpers",
        ":micro_allocator",
        ":micro_arena_constants",
        ":micro_common",
        ":test_helpers",
        "//tensorflow/lite/micro/arena_allocator:simple_memory_allocator",
        "//tensorflow/lite/micro/kernels:kernel_util",
        "//tensorflow/lite/micro/memory_planner:greedy_memory_planner",
        "//tensorflow/lite/micro/memory_planner:memory_plan_struct",
        "//tensorflow/lite/micro/memory_planner:non_persistent_buffer_planner_shim",
        "//tensorflow/lite/micro/testing:micro_test",
        "//tensorflow/lite/micro/testing:test_conv_model",
    ],
)

tflm_cc_test(
    name = "micro_allocation_info_test",
    srcs = [
        "micro_allocation_info_test.cc",
    ],
    deps = [
        ":micro_allocator",
        ":test_helpers",
        "//tensorflow/lite/micro/arena_allocator:simple_memory_allocator",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "recording_micro_allocator_test",
    srcs = [
        "recording_micro_allocator_test.cc",
    ],
    deps = [
        ":micro_allocator",
        ":op_resolvers",
        ":recording_allocators",
        ":test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
        "//tensorflow/lite/micro/testing:test_conv_model",
    ],
)

tflm_cc_test(
    name = "flatbuffer_utils_test",
    srcs = [
        "flatbuffer_utils_test.cc",
    ],
    tags = [
        "nomsan",  # TODO(b/192311485): See http://b/192311485#comment2
    ],
    deps = [
        ":flatbuffer_utils",
        ":test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
        "//third_party/flatbuffers:runtime_cc",
    ],
)

tflm_cc_test(
    name = "memory_helpers_test",
    srcs = [
        "memory_helpers_test.cc",
    ],
    deps = [
        ":memory_helpers",
        ":micro_context",
        ":test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "span_test",
    size = "small",
    srcs = [
        "span_test.cc",
    ],
    deps = [
        ":span",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "testing_helpers_test",
    srcs = [
        "testing_helpers_test.cc",
    ],
    deps = [
        ":micro_arena_constants",
        ":micro_framework",
        "//tensorflow/lite/micro:test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "micro_utils_test",
    srcs = [
        "micro_utils_test.cc",
    ],
    deps = [
        ":micro_utils",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "micro_time_test",
    srcs = [
        "micro_time_test.cc",
    ],
    deps = [
        ":micro_time",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "micro_resource_variable_test",
    srcs = ["micro_resource_variable_test.cc"],
    deps = [
        ":micro_common",
        ":micro_context",
        ":micro_resource_variable",
        ":micro_utils",
        ":test_helpers",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "memory_arena_threshold_test",
    srcs = [
        "memory_arena_threshold_test.cc",
    ],
    deps = [
        ":memory_helpers",
        ":op_resolvers",
        ":recording_allocators",
        "//tensorflow/lite/micro/benchmarks:keyword_scrambled_model_data",
        "//tensorflow/lite/micro/kernels:micro_ops",
        "//tensorflow/lite/micro/memory_planner:greedy_memory_planner",
        "//tensorflow/lite/micro/testing:micro_test",
        "//tensorflow/lite/micro/testing:test_conv_model",
    ],
)

tflm_cc_test(
    name = "static_vector_test",
    size = "small",
    srcs = [
        "static_vector_test.cc",
    ],
    deps = [
        ":static_vector",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

tflm_cc_test(
    name = "hexdump_test",
    size = "small",
    srcs = [
        "hexdump_test.cc",
    ],
    deps = [
        ":hexdump",
        ":span",
        "//tensorflow/lite/micro/testing:micro_test",
    ],
)

CORE_SMOKE_TEST_TARGETS = [
    ":micro_allocator_test",
    ":micro_interpreter_test",
    ":micro_log_test",
    ":micro_mutable_op_resolver_test",
    ":micro_utils_test",
]

test_suite(
    name = "core_smoke_tests",
    tests = CORE_SMOKE_TEST_TARGETS,
)

CORE_FRAMEWORK_TEST_TARGETS = [
    ":fake_micro_context_test",
    ":flatbuffer_utils_test",
    ":hexdump_test",
    ":memory_helpers_test",
    ":micro_allocation_info_test",
    ":micro_allocator_test",
    ":micro_interpreter_context_test",
    ":micro_interpreter_graph_test",
    ":micro_interpreter_test",
    ":micro_log_test",
    ":micro_mutable_op_resolver_test",
    ":micro_resource_variable_test",
    ":micro_time_test",
    ":micro_utils_test",
    ":recording_micro_allocator_test",
    ":span_test",
    ":static_vector_test",
    ":testing_helpers_test",
    "//signal/micro/kernels:delay_test",
    "//signal/micro/kernels:energy_test",
    "//signal/micro/kernels:fft_test",
    "//signal/micro/kernels:filter_bank_log_test",
    "//signal/micro/kernels:filter_bank_spectral_subtraction_test",
    "//signal/micro/kernels:filter_bank_square_root_test",
    "//signal/micro/kernels:filter_bank_test",
    "//signal/micro/kernels:framer_test",
    "//signal/micro/kernels:overlap_add_test",
    "//signal/micro/kernels:pcan_test",
    "//signal/micro/kernels:stacker_test",
    "//signal/micro/kernels:window_test",
    "//signal/src/kiss_fft_wrappers:kiss_fft_wrappers_test",
    "//tensorflow/lite/micro/arena_allocator:non_persistent_arena_buffer_allocator_test",
    "//tensorflow/lite/micro/arena_allocator:persistent_arena_buffer_allocator_test",
    "//tensorflow/lite/micro/arena_allocator:recording_simple_memory_allocator_test",
    "//tensorflow/lite/micro/arena_allocator:simple_memory_allocator_test",
    "//tensorflow/lite/micro/examples/hello_world:hello_world_test",
    "//tensorflow/lite/micro/examples/micro_speech:micro_speech_test",
    "//tensorflow/lite/micro/examples/person_detection:detection_responder_test",
    "//tensorflow/lite/micro/examples/person_detection:image_provider_test",
    "//tensorflow/lite/micro/memory_planner:greedy_memory_planner_test",
    "//tensorflow/lite/micro/memory_planner:linear_memory_planner_test",
    "//tensorflow/lite/micro/memory_planner:non_persistent_buffer_planner_shim_test",
    "//tensorflow/lite/micro/testing:test_all_op_resolver_test",
    "//tensorflow/lite/micro/testing:util_test",
    "//tensorflow/lite/micro/testing:util_v2_test",
    "//tensorflow/lite/micro/tools/gen_micro_mutable_op_resolver:micro_mutable_op_resolver_test",
]

test_suite(
    name = "core_framework_tests",
    tests = CORE_FRAMEWORK_TEST_TARGETS,
)

tflm_platform_test_suite(
    name = "core",
    extra_target_profiles = {
        ":memory_arena_threshold_test": "compression",
        ":micro_time_test": "corstone300",
    },
    profiles = [
        "compression",
        "cortex_m4",
        "cortex_m55",
        "xtensa_hifi3z",
        "xtensa_hifi4",
        "xtensa_hifi5",
    ],
    smoke_profiles = [
        "corstone300",
        "cortex_m0",
        "hexagon",
        "xtensa_fusion_f1",
        "xtensa_hifi3z",
        "xtensa_hifi4",
        "xtensa_hifi5",
        "xtensa_vision_p6",
    ],
    smoke_targets = CORE_SMOKE_TEST_TARGETS,
    targets = CORE_FRAMEWORK_TEST_TARGETS,
)

bzl_library(
    name = "build_def_bzl",
    srcs = ["build_def.bzl"],
    visibility = [":micro"],
)
