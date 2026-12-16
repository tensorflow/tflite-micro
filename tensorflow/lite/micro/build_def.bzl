"""TfLite Micro BUILD options."""

load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")

INCOMPATIBLE_WITH_WINDOWS = select({
    "@platforms//os:windows": ["@platforms//:incompatible"],
    "//conditions:default": [],
})

def tflm_copts():
    """Returns the default copts for targets in TFLM.

    This function returns the default copts used by tflm_cc_* targets in TFLM.
    It is typically unnecessary to use this function directly; however, it may
    be useful when additively overriding the defaults for a particular target.
    """
    return select({
        "@platforms//os:windows": [
            "/GR-",
            "/DFLATBUFFERS_LOCALE_INDEPENDENT=0",
        ],
        "//conditions:default": [
            "-fno-asynchronous-unwind-tables",
            "-fno-exceptions",
            "-fno-sanitize=alignment",
            "-Wall",
            "-Wno-unused-parameter",
            "-Wnon-virtual-dtor",
            "-DFLATBUFFERS_LOCALE_INDEPENDENT=0",
        ],
    })

def micro_copts():
    """A deprecated alias for tflm_copts, kept for out-of-tree users.

    This deprecated function serves as an alias for tflm_copts(). It is retained
    for the benefit of code outside the open-source TFLM repository.
    """
    return tflm_copts()

def tflm_defines():
    """Returns the default preprocessor defines for targets in TFLM.

    This function returns the default preprocessor defines used by tflm_cc_*
    targets in TFLM. As with tflm_copts(), it is typically unnecessary to use
    this function directly; however, it may be useful when additively
    overriding the defaults for a particular target.
    """
    defines = []

    # Single rounding is the default in TFLM headers, so only emit
    # TFLITE_SINGLE_ROUNDING=0 when disabled to avoid leaking =1 into
    # downstream targets that also depend on TFLite/LiteRT.
    defines += select({
        "//tensorflow/lite/micro:with_single_rounding_enabled": [],
        "//conditions:default": ["TFLITE_SINGLE_ROUNDING=0"],
    })

    defines += select({
        "//tensorflow/lite/micro/kernels:cmsis_nn_default": ["CMSIS_NN"],
        "//tensorflow/lite/micro/kernels:cmsis_nn_ethos_u_default": [
            "CMSIS_NN",
            "ETHOSU",
            "ETHOS_U",
        ],
        "//tensorflow/lite/micro/kernels:hexagon_default": [
            "HEXAGON",
            "HEXAGON_ASM",
        ],
        "//tensorflow/lite/micro/kernels:xtensa_fusion_f1_default": [
            "XTENSA=1",
            "HIFI4=1",
        ],
        "//tensorflow/lite/micro/kernels:xtensa_hifi_3_default": [
            "XTENSA=1",
            "HIFI3=1",
        ],
        "//tensorflow/lite/micro/kernels:xtensa_hifi_3z_default": [
            "XTENSA=1",
            "HIFI4=1",
        ],
        "//tensorflow/lite/micro/kernels:xtensa_hifi_4_default": [
            "XTENSA=1",
            "HIFI4=1",
        ],
        "//tensorflow/lite/micro/kernels:xtensa_hifi_5_default": [
            "XTENSA=1",
            "HIFI5=1",
        ],
        "//tensorflow/lite/micro/kernels:xtensa_hifimini_default": [
            "XTENSA=1",
            "HIFIMINI=1",
        ],
        "//tensorflow/lite/micro/kernels:xtensa_vision_p6_default": [
            "XTENSA=1",
            "VISION_P6=1",
        ],
        "//conditions:default": [],
    })

    return defines

def tflm_cc_binary(copts = tflm_copts(), defines = tflm_defines(), **kwargs):
    cc_binary(
        copts = copts,
        defines = defines,
        **kwargs
    )

def tflm_cc_library(copts = tflm_copts(), defines = tflm_defines(), features = [], **kwargs):
    cc_library(
        copts = copts,
        defines = defines,
        features = ["parse_headers"] + features,
        **kwargs
    )

def tflm_cc_test(copts = tflm_copts(), defines = tflm_defines(), **kwargs):
    cc_test(
        copts = copts,
        defines = defines,
        **kwargs
    )

def generate_cc_arrays(name, src, out, visibility = None):
    native.genrule(
        name = name,
        srcs = [
            src,
        ],
        outs = [
            out,
        ],
        cmd = "$(location //tensorflow/lite/micro/tools:generate_cc_arrays) $@ $<",
        tools = ["//tensorflow/lite/micro/tools:generate_cc_arrays"],
        visibility = visibility,
    )

def tflm_kernel_cc_library(
        name,
        srcs = [],
        hdrs = [],
        accelerated_srcs = {},
        deps = [],
        **kwargs):
    """Creates a cc_library with the optional accelerated target sources.

    Note:
      Bazel macros cannot evaluate a select() statement. Therefore, the accelerated_srcs and
      accelerated_hdrs are passed as a dictionary, and the select statement is generated from the
      supplied dictionary.

    Args:
      name: The name of the target.
      srcs: The non-accelerated TFLM kernel source files.
      hdrs: The non-accelerated TFLM kernel header files.
      accelerated_srcs: A dictionary organized as {target: accelerated tflm kernel sources}.
      deps: The library's dependencies.
      **kwargs: Arguments passed into the cc_library.
    """

    all_srcs = {
        "//conditions:default": srcs,
    }

    # Identify all of the sources for each target. This ends up creating a dictionary for both the
    # sources and headers that looks like the following:
    # {
    #   "target1" : [target1_srcs] + [reference_srcs that aren't accelerated],
    #   "target2" : [target2_srcs] + [reference_srcs that aren't accelerated],
    #   "//conditions:default": [reference_srcs]
    # }
    for target in accelerated_srcs:
        target_srcs = accelerated_srcs[target]
        target_src_filenames = [src.split("/")[-1] for src in target_srcs]
        all_target_srcs = target_srcs

        # Filter out all reference ops that have accelerated implementations.
        for src in srcs:
            if src not in target_src_filenames:
                all_target_srcs.append(src)

        all_srcs[target] = all_target_srcs

    tflm_cc_library(
        name = name,
        srcs = select(all_srcs),
        hdrs = hdrs,
        deps = deps,
        **kwargs
    )
