"""Bazel macro for a Jupyter notebook authored in markdown."""

load("@rules_python//python:defs.bzl", "py_binary")
load("@rules_shell//shell:sh_binary.bzl", "sh_binary")
load("@rules_shell//shell:sh_test.bzl", "sh_test")
load("//python:py_rules.bzl", "TFLM_PYTHON_INTERPRETERS", "tflm_python_interpreter_args")
load("//tensorflow/lite/micro:build_def.bzl", "INCOMPATIBLE_WITH_WINDOWS")

_TOOLS = "//tensorflow/lite/micro/tools/notebook"

def tflm_notebook(name, packages = [], test_size = "large", test_tags = []):
    """Defines the targets for the notebook NAME.md in this package.

    The notebook is authored and edited as markdown in the jupytext format, in
    NAME.md. Google Colab cannot open markdown notebooks, so the equivalent
    .ipynb notebook is generated and committed to git as NAME.ipynb, from which
    Colab can open it straight from GitHub. Committing the generated file risks
    inconsistency between the markdown source and the saved notebook, so a test
    ensures they match.

    Defines these targets:

      NAME_ipynb: generates the .ipynb notebook from NAME.md.
      NAME_ipynb_update: `bazel run` this target after editing NAME.md, to
          copy the generated notebook into the source tree as NAME.ipynb.
      NAME_ipynb_test: fails if NAME.ipynb does not match the notebook
          generated from NAME.md.
      NAME_lab: `bazel run` this target to start JupyterLab on NAME.md.
      NAME_run: `bazel run` this target to run the notebook end to end.
      NAME_test: runs the notebook end to end against the tflite-micro wheel
          built from the working tree. Fails if a cell raises an error. The
          test installs packages from PyPI, so it needs network access.

    Args:
      name: The notebook's file name, without the .md extension.
      packages: Pip requirements for the packages Colab preinstalls that the
          notebook uses. The JupyterLab and run targets install these into the
          notebook's environment.
      test_size: The size of NAME_test.
      test_tags: Tags for NAME_test, such as "manual" for a notebook too
          costly to run with the other tests.
    """
    source = name + ".md"
    saved = name + ".ipynb"
    package = native.package_name()

    native.genrule(
        name = name + "_ipynb",
        srcs = [source],
        outs = [name + "_generated.ipynb"],
        cmd = "$(execpath %s:md_to_ipynb) $(execpath %s) $@" % (_TOOLS, source),
        target_compatible_with = INCOMPATIBLE_WITH_WINDOWS,
        tools = [_TOOLS + ":md_to_ipynb"],
    )

    sh_binary(
        name = name + "_ipynb_update",
        srcs = [_TOOLS + ":ipynb_update.sh"],
        args = [
            "$(rootpath :%s_ipynb)" % name,
            package + "/" + saved,
        ],
        data = [":" + name + "_ipynb"],
        target_compatible_with = INCOMPATIBLE_WITH_WINDOWS,
    )

    sh_test(
        name = name + "_ipynb_test",
        size = "small",
        srcs = [_TOOLS + ":ipynb_test.sh"],
        args = [
            "$(rootpath %s)" % saved,
            "$(rootpath :%s_ipynb)" % name,
            "//%s:%s_ipynb_update" % (package, name),
        ],
        data = [
            saved,
            ":" + name + "_ipynb",
        ],
        tags = ["notap"],
        target_compatible_with = INCOMPATIBLE_WITH_WINDOWS,
    )

    for target, mode in [("lab", "lab"), ("run", "execute")]:
        py_binary(
            name = name + "_" + target,
            srcs = [_TOOLS + ":notebook_tool.py"],
            args = [
                mode,
                package + "/" + source,
                # Bazel drops an empty argument, so give the list a prefix.
                "--packages=" + ",".join(packages),
            ],
            data = [_TOOLS + ":notebook_execute.py"],
            main = _TOOLS + ":notebook_tool.py",
            target_compatible_with = INCOMPATIBLE_WITH_WINDOWS,
        )

    sh_test(
        name = name + "_test",
        size = test_size,
        srcs = [_TOOLS + ":notebook_test.sh"],
        args = ["$(rootpath //python/tflite_micro:whl)"] +
               tflm_python_interpreter_args() + [
            "$(rootpath %s:notebook_execute.py)" % _TOOLS,
            "$(rootpath %s)" % source,
        ] + packages,
        data = [
            source,
            _TOOLS + ":notebook_execute.py",
            "//python/tflite_micro:whl",
        ] + TFLM_PYTHON_INTERPRETERS,
        tags = [
            # Skip the configurations //python/tflite_micro:whl_test skips.
            "noasan",
            "nomsan",
            "notap",
            "noubsan",
            # pip installs the notebook's packages from PyPI.
            "requires-network",
        ] + test_tags,
        target_compatible_with = INCOMPATIBLE_WITH_WINDOWS,
    )
