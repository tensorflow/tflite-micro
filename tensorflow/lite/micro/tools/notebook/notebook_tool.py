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
"""Opens or runs a notebook in a Colab-like environment.

tflm_notebook() in notebook.bzl defines two targets for each notebook
that run this tool. For a notebook named NAME:

    bazel run //<package>:NAME_lab
        Starts JupyterLab with the markdown source open as text. To edit
        and run it as a notebook, right-click it in the file browser and
        choose Open With > Jupytext Notebook. Edits save to the source
        tree; run NAME_ipynb_update afterward. Arguments after -- go to
        jupyter lab, e.g., --ip=<address>.

    bazel run //<package>:NAME_run
        Runs the notebook and writes the result, with outputs, to the
        directory bazel was invoked from.

The notebook runs in a virtual environment, kept in the user cache
directory, that holds JupyterLab and the Colab-preinstalled packages the
notebook uses. A notebook that installs the released tflite-micro wheel
itself does not test the working tree. The first run downloads packages
and needs network access.

Usage: notebook_tool.py MODE SOURCE --packages=PACKAGES [ARGS...]

MODE is "lab" or "execute". SOURCE is the notebook's markdown source,
relative to the workspace root. PACKAGES is a comma-separated list of
pip requirements, possibly empty, to install with the base packages.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

BASE_PACKAGES = [
  "ipykernel",
  "jupyterlab",
  "jupytext",
  "nbclient",
]


def venv_dir(notebook):
  cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
  return cache / "tflite-micro" / f"{notebook}-venv"


def _runs(python):
  """Returns whether the interpreter at the path starts."""
  try:
    return (
      subprocess.run([python, "--version"], capture_output=True).returncode == 0
    )
  except OSError:
    return False


def ensure_venv(notebook, packages):
  """Creates the environment if needed and returns its bin directory."""
  venv = venv_dir(notebook)
  python = venv / "bin" / "python"

  # The venv links to bazel's interpreter, which goes away if bazel's cache
  # is cleaned.
  if venv.exists() and not _runs(python):
    print(f"Recreating broken environment {venv}")
    shutil.rmtree(venv)

  if not venv.exists():
    print(f"Creating notebook environment {venv}")
    print("The first run downloads packages from PyPI and takes a few minutes.")
    subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True)

  subprocess.run(
    [venv / "bin" / "pip", "install", "--quiet", *BASE_PACKAGES, *packages],
    check=True,
  )
  return venv / "bin"


def main():
  mode, source, packages = sys.argv[1:4]
  extra = sys.argv[4:]
  packages = [p for p in packages.removeprefix("--packages=").split(",") if p]

  workspace = os.environ.get("BUILD_WORKSPACE_DIRECTORY")
  if not workspace:
    sys.exit("Run this tool via `bazel run`; see the module docstring.")
  source = Path(workspace) / source
  notebook = source.stem

  bindir = ensure_venv(notebook, packages)

  if mode == "lab":
    # Replace this process so ctrl-C reaches the server.
    os.execv(bindir / "jupyter", ["jupyter", "lab", *extra, str(source)])
  elif mode == "execute":
    workdir = os.environ.get("BUILD_WORKING_DIRECTORY", os.getcwd())
    helper = Path(__file__).with_name("notebook_execute.py")
    result = subprocess.run(
      [
        bindir / "python",
        helper,
        source,
        Path(workdir) / f"{notebook}.executed.ipynb",
        workdir,
      ]
    )
    sys.exit(result.returncode)
  else:
    sys.exit(f"Unknown mode {mode!r}; expected 'lab' or 'execute'.")


if __name__ == "__main__":
  main()
