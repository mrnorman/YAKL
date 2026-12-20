#!/bin/bash

set -u

if (( $# != 1 )); then
  echo "Usage: $0 <configuration-list>" >&2
  exit 2
fi

ulimit -c 0

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
YAKL_MACHINE_MATRIX_BUILD_ROOT="${YAKL_FRONTIER_MATRIX_BUILD_ROOT:-${SCRIPT_DIR}/kokkos-matrix/frontier}" \
  exec "${SCRIPT_DIR}/test_machine_matrix.sh" frontier "$1"
