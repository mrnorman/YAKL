#!/bin/bash

set -uo pipefail

if (( $# != 2 )); then
  echo "Usage: $0 <machine-name> <configuration-list>" >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
YAKL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
MACHINE_NAME="$1"
MACHINE_TITLE="${MACHINE_NAME^}"
MACHINE_DIR="${SCRIPT_DIR}/machines/${MACHINE_NAME}"
MATRIX_BUILD_ROOT="${YAKL_MACHINE_MATRIX_BUILD_ROOT:-${SCRIPT_DIR}/kokkos-matrix/${MACHINE_NAME}}"
CONFIGURATION_LIST="$2"
CONFIG_ENVIRONMENTS=()
CONFIG_VERSIONS=()
FAILED_CONFIGURATIONS=()

if [[ ! -d "${MACHINE_DIR}" ]]; then
  echo "ERROR: No machine environments found under ${MACHINE_DIR}" >&2
  exit 1
fi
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
    echo "ERROR: Expected '<environment.env> <kokkos-version>' at ${CONFIGURATION_LIST}:${LINE_NUMBER}" >&2
    exit 2
  fi
  case "${ENVIRONMENT_FILE}" in
    "${MACHINE_NAME}"_*.env) ;;
    *)
      echo "ERROR: Environment must be a ${MACHINE_NAME}_*.env file: ${ENVIRONMENT_FILE}" >&2
      exit 2
      ;;
  esac
  if [[ ! -f "${MACHINE_DIR}/${ENVIRONMENT_FILE}" ]]; then
    echo "ERROR: Environment file not found: ${MACHINE_DIR}/${ENVIRONMENT_FILE}" >&2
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

echo "${MACHINE_TITLE} selected test matrix"
echo "  Configuration pairs: ${#CONFIG_ENVIRONMENTS[@]}"
echo "  Index widths: 64 32"
echo "  Configuration list: ${CONFIGURATION_LIST}"
echo "  Build root: ${MATRIX_BUILD_ROOT}"

for CONFIGURATION_INDEX in "${!CONFIG_ENVIRONMENTS[@]}"; do
  ENVIRONMENT_FILE="${CONFIG_ENVIRONMENTS[${CONFIGURATION_INDEX}]}"
  KOKKOS_VERSION="${CONFIG_VERSIONS[${CONFIGURATION_INDEX}]}"
  ENVIRONMENT_NAME="${ENVIRONMENT_FILE%.env}"

  echo
  echo "======================================================================"
  echo "Testing ${ENVIRONMENT_FILE} with Kokkos ${KOKKOS_VERSION}"
  echo "======================================================================"

  if (
    source "${MACHINE_DIR}/${ENVIRONMENT_FILE}" || exit 1
    export YAKL_KOKKOS_MATRIX_BUILD_ROOT="${MATRIX_BUILD_ROOT}/${ENVIRONMENT_NAME}"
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
  echo "${MACHINE_TITLE} matrix failed for: ${FAILED_CONFIGURATIONS[*]}" >&2
  exit 1
fi

echo "All selected ${MACHINE_NAME} configuration pairs passed with both index widths"
