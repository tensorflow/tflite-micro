#!/bin/sh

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

# Run a notebook against the tflite-micro wheel built from the working tree.
# Install the wheel, a Jupyter kernel, and the notebook's packages in a fresh
# virtual environment, then run the notebook's cells in order. Fail the test if
# a cell raises an error. See tflm_notebook() in notebook.bzl.
#
# Usage: notebook_test.sh WHEEL PYTHON EXECUTE SOURCE [PACKAGE...]
#
# EXECUTE is notebook_execute.py. SOURCE is the notebook's markdown source.
# PACKAGE arguments are pip requirements for the notebook's packages.
#
# Write the executed notebook, with its outputs, to the test's undeclared
# outputs, so that a failure can be inspected.

set -e

wheel="$1"
# Resolve the interpreter's symlinks, for the reason given in
# //python/tflite_micro:whl_test.sh.
python_bin="$(realpath "$2")"
execute="$3"
source="$4"
shift 4

work="$(mktemp -d "${TEST_TMPDIR:-/tmp}/notebook.XXXXXX")"

# Give the wheel a fixed version that pip accepts, for the reason given in
# //python/tflite_micro:whl_test.sh.
tags="$(basename "$wheel" .whl | sed 's/.*-\([^-]*-[^-]*-[^-]*\)$/\1/')"
safe_wheel="$work/tflite_micro-0.0.0-$tags.whl"
cp "$wheel" "$safe_wheel"

"$python_bin" -m venv "$work/venv"

# Keep pip's cache and Jupyter's runtime files out of the user's home
# directory, which the sandbox may not allow writes to.
export PIP_NO_CACHE_DIR=true
export HOME="$work/home"
mkdir "$HOME"

"$work/venv/bin/pip" install --quiet \
    ipykernel jupytext nbclient "$safe_wheel" "$@"

# Run the notebook in an empty directory, so that it imports tflite_micro from
# the installed wheel, not from a directory of that name in the runfiles. The
# notebook finds the package installed and skips installing it from PyPI.
mkdir "$work/run"
"$work/venv/bin/python" "$execute" \
    "$source" \
    "${TEST_UNDECLARED_OUTPUTS_DIR:-$work}/$(basename "$source" .md).executed.ipynb" \
    "$work/run"
