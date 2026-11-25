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

# Ensure the consistency between a notebook's markdown source and the
# notebook generated from it that has been saved to git. Compare the saved
# notebook to the one generated from the current source. Fail the test (return
# 1) if they are not identical. See tflm_notebook() in notebook.bzl.
#
# Usage: ipynb_test.sh SAVED GENERATED UPDATE_TARGET

set -e

saved="$1"
generated="$2"
update_target="$3"

if diff -q "$saved" "$generated"
then
    exit 0
else
    cat <<HERE
    FAILURE: "$(basename "$saved")" in the source tree does not match the
    notebook generated from the current "$(basename "$saved" .ipynb).md". Run

        bazel run $update_target

    to update "$(basename "$saved")", and commit the changes to git. See
    tflm_notebook() in //tensorflow/lite/micro/tools/notebook:notebook.bzl for
    more detail.
HERE
    exit 1
fi
