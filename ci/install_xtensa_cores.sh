#!/usr/bin/env bash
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

set -e

XTENSA_VERSION="RJ-2026.6-linux"
XTENSA_VERSION_UNDERSCORE="RJ_2026_6"

mkdir -p "/opt/xtensa/licenses/${XTENSA_VERSION}"
mkdir -p /opt/xtensa/XtDevTools/install/tools/

echo "Extracting XtensaTools ${XTENSA_VERSION}..."
tar xzf "XtensaTools_${XTENSA_VERSION_UNDERSCORE}_linux.tgz" --dir /opt/xtensa/XtDevTools/install/tools/

XTENSA_TOOLS_DIR="/opt/xtensa/XtDevTools/install/tools/${XTENSA_VERSION}/XtensaTools"
mkdir -p "${XTENSA_TOOLS_DIR}/config"

install_core() {
  local core_archive=$1
  local core_name=$2
  local core_dir="/opt/xtensa/licenses/${XTENSA_VERSION}/${core_name}"

  if [[ -f "/opt/xtensa/${core_archive}" ]]; then
    echo "Installing Xtensa core: ${core_name} from ${core_archive}..."
    cd /opt/xtensa/
    tar xzf "${core_archive}" --dir "/opt/xtensa/licenses/${XTENSA_VERSION}/"
    if [[ -d "/opt/xtensa/licenses/${XTENSA_VERSION}/${XTENSA_VERSION}/${core_name}" ]]; then
      mv "/opt/xtensa/licenses/${XTENSA_VERSION}/${XTENSA_VERSION}/${core_name}" "${core_dir}"
      rmdir "/opt/xtensa/licenses/${XTENSA_VERSION}/${XTENSA_VERSION}" 2>/dev/null || true
    fi

    if [[ -x "${core_dir}/install" ]]; then
      (cd "${core_dir}" && ./install --xtensa-tools "${XTENSA_TOOLS_DIR}" --no-default --no-replace)
    else
      # Fallback for pre-configured core archives without Cadence's ./install binary.
      sed -i \
        -e "s|^install-prefix = .*|install-prefix = ${XTENSA_TOOLS_DIR}|g" \
        -e "s|^config-prefix = .*|config-prefix = ${core_dir}|g" \
        -e "s|^xtensa-tools = .*|xtensa-tools = ${XTENSA_TOOLS_DIR}/Tools|g" \
        -e "s|^tc-tools = .*|tc-tools = ${XTENSA_TOOLS_DIR}/TIE|g" \
        -e "s|\.\./\.\./\.\./\.\./\.\./unsupported_toolchains/xtensa/${XTENSA_VERSION_UNDERSCORE}/XtensaTools|${XTENSA_TOOLS_DIR}|g" \
        -e "s|\.\./\.\./${core_name}|${core_dir}|g" \
        -e "s|/usr/local/google/home/[^/]*/xtensa/[^/]*/install/builds/${XTENSA_VERSION}/${core_name}|${core_dir}|g" \
        -e "s|/usr/local/google/home/[^/]*/xtensa/[^/]*/install/tools/${XTENSA_VERSION}/XtensaTools|${XTENSA_TOOLS_DIR}|g" \
        "${core_dir}/config/default-params" \
        "${core_dir}/config/${core_name}-params"

      cp "${core_dir}/config/${core_name}-params" "${XTENSA_TOOLS_DIR}/config/${core_name}-params"
    fi

    # Remove unused RTL/SystemC examples, docs, and source trees to reduce image size.
    rm -rf "${core_dir}/examples" "${core_dir}/src" "${core_dir}/doc"
  else
    echo "Warning: Archive /opt/xtensa/${core_archive} not found, skipping."
  fi
}

install_core "XRC_FusionF1_All_cache_linux.tgz" "XRC_FusionF1_All_cache"
install_core "mini1m1m_RG_linux.tgz" "mini1m1m_RG"
install_core "hifi3z_ss_spfpu_7_linux.tgz" "hifi3z_ss_spfpu_7"
install_core "hifi4_ss_spfpu_7_linux.tgz" "hifi4_ss_spfpu_7"
install_core "hifi5s_ss_sphpdpfpu_nn7_linux.tgz" "hifi5s_ss_sphpdpfpu_nn7"
install_core "visionp6_ao_bm_linux.tgz" "visionp6_ao_bm"
