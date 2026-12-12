load("@rules_python//python:defs.bzl", "py_binary", "py_library")
load("//python:py_rules.bzl", "tflm_py_test")
load(
    "//tensorflow/lite/micro:build_def.bzl",
    "INCOMPATIBLE_WITH_WINDOWS",
)

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = ["//:__subpackages__"],
)

# Used by tflm_notebook() in notebook.bzl.
exports_files([
    "ipynb_test.sh",
    "ipynb_update.sh",
    "notebook_execute.py",
    "notebook_test.sh",
    "notebook_tool.py",
])

py_library(
    name = "md_to_ipynb_lib",
    srcs = ["md_to_ipynb.py"],
    deps = ["//third_party/py/yaml"],
)

py_binary(
    # Converts a jupytext markdown notebook to .ipynb with deterministic cell
    # ids, so that generated output can be diffed against a saved copy.
    name = "md_to_ipynb",
    srcs = ["md_to_ipynb.py"],
    deps = [":md_to_ipynb_lib"],
)

tflm_py_test(
    name = "md_to_ipynb_test",
    size = "small",
    srcs = ["md_to_ipynb_test.py"],
    target_compatible_with = INCOMPATIBLE_WITH_WINDOWS,
    deps = [":md_to_ipynb_lib"],
)
