#!/bin/bash

set -uo pipefail

if (( $# != 1 )); then
  echo "Usage: $0 <configuration-list>" >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
YAKL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
MATRIX_BUILD_ROOT="${YAKL_MACHINE_MATRIX_BUILD_ROOT:-${SCRIPT_DIR}/kokkos-matrix}"
CONFIGURATION_LIST="$1"
CONFIG_ENVIRONMENTS=()
CONFIG_VERSIONS=()
FAILED_CONFIGURATIONS=()

if [[ ! -f "${CONFIGURATION_LIST}" ]]; then
  echo "ERROR: Configuration list not found: ${CONFIGURATION_LIST}" >&2
  exit 1
fi

LINE_NUMBER=0
while IFS=$' \t' read -r ENVIRONMENT_FILE KOKKOS_VERSION EXTRA || [[ -n "${ENVIRONMENT_FILE:-}" ]]; do
  ((LINE_NUMBER += 1))
  if [[ -z "${ENVIRONMENT_FILE:-}" || "${ENVIRONMENT_FILE}" == \#* ]]; then
    continue
  fi
  if [[ -z "${KOKKOS_VERSION:-}" || -n "${EXTRA:-}" ]]; then
    echo "ERROR: Expected '<environment-path.env> <kokkos-version>' at ${CONFIGURATION_LIST}:${LINE_NUMBER}" >&2
    exit 2
  fi
  if [[ "${ENVIRONMENT_FILE}" != *.env ]]; then
    echo "ERROR: Environment path must end in .env: ${ENVIRONMENT_FILE}" >&2
    exit 2
  fi
  if [[ "${ENVIRONMENT_FILE}" != /* ]]; then
    ENVIRONMENT_FILE="${PWD}/${ENVIRONMENT_FILE}"
  fi
  if [[ ! -f "${ENVIRONMENT_FILE}" ]]; then
    echo "ERROR: Environment file not found: ${ENVIRONMENT_FILE}" >&2
    exit 1
  fi
  if [[ ! -f "${YAKL_ROOT}/external/kokkos-${KOKKOS_VERSION}/CMakeLists.txt" ]]; then
    echo "ERROR: Kokkos ${KOKKOS_VERSION} submodule not found under ${YAKL_ROOT}/external" >&2
    echo "Run: git submodule update --init --checkout external/kokkos-${KOKKOS_VERSION}" >&2
    exit 1
  fi
  CONFIG_ENVIRONMENTS+=("${ENVIRONMENT_FILE}")
  CONFIG_VERSIONS+=("${KOKKOS_VERSION}")
done < "${CONFIGURATION_LIST}"

if (( ${#CONFIG_ENVIRONMENTS[@]} == 0 )); then
  echo "ERROR: No configuration pairs found in ${CONFIGURATION_LIST}" >&2
  exit 1
fi

echo "Selected test matrix"
echo "  Configuration pairs: ${#CONFIG_ENVIRONMENTS[@]}"
echo "  Index widths: 64 32"
echo "  Configuration list: ${CONFIGURATION_LIST}"
echo "  Build root: ${MATRIX_BUILD_ROOT}"

for CONFIGURATION_INDEX in "${!CONFIG_ENVIRONMENTS[@]}"; do
  ENVIRONMENT_FILE="${CONFIG_ENVIRONMENTS[${CONFIGURATION_INDEX}]}"
  KOKKOS_VERSION="${CONFIG_VERSIONS[${CONFIGURATION_INDEX}]}"
  ENVIRONMENT_NAME="${ENVIRONMENT_FILE##*/}"
  ENVIRONMENT_NAME="${ENVIRONMENT_NAME%.env}"
  ENVIRONMENT_PATH_HASH="$(printf '%s' "${ENVIRONMENT_FILE}" | cksum)"
  ENVIRONMENT_PATH_HASH="${ENVIRONMENT_PATH_HASH%% *}"
  ENVIRONMENT_BUILD_ROOT="${MATRIX_BUILD_ROOT}/${ENVIRONMENT_NAME}-${ENVIRONMENT_PATH_HASH}"

  echo
  echo "======================================================================"
  echo "Testing ${ENVIRONMENT_FILE} with Kokkos ${KOKKOS_VERSION}"
  echo "======================================================================"

  if (
    ulimit -c 0
    source "${ENVIRONMENT_FILE}" || exit 1
    export YAKL_KOKKOS_MATRIX_BUILD_ROOT="${ENVIRONMENT_BUILD_ROOT}"
    "${SCRIPT_DIR}/test_kokkos_versions.sh" "${KOKKOS_VERSION}"
  ); then
    echo "${ENVIRONMENT_FILE} + Kokkos ${KOKKOS_VERSION}: PASS"
  else
    echo "${ENVIRONMENT_FILE} + Kokkos ${KOKKOS_VERSION}: FAIL" >&2
    FAILED_CONFIGURATIONS+=("${ENVIRONMENT_FILE}/${KOKKOS_VERSION}")
  fi
done

echo
echo "======================================================================"
if (( ${#FAILED_CONFIGURATIONS[@]} != 0 )); then
  echo "Selected matrix failed for: ${FAILED_CONFIGURATIONS[*]}" >&2
  exit 1
fi

echo "All selected configuration pairs passed with both index widths"
