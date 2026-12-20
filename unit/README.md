# Running the YAKL unit tests

## Initialize the Kokkos submodules

YAKL pins Kokkos 4.7.00, 5.2.0, and 5.3.1 as submodules under `external/`. Their URLs use SSH, so your GitHub SSH key must be configured.
The submodules have `update = none` to prevent a generic recursive submodule update from changing them implicitly. Initialize them
explicitly with `--checkout`:

```bash
git clone git@github.com:mrnorman/YAKL.git
cd YAKL
git submodule update --init --checkout external/kokkos-4.7.00 external/kokkos-5.2.0 external/kokkos-5.3.1
```

## Run Kokkos versions for one environment

Source one machine environment, then run the version driver from `unit/build`. Omitting the version tests all three; supplying a
version limits the run to that version:

```bash
cd unit/build
source machines/[machine_name]/[environment].env
./test_kokkos_versions.sh 5.3.1
```

Each selected version is configured, built, and tested with `ctest -V` using both 64- and 32-bit indices. Each configuration has
an independent build tree under `unit/build/kokkos-matrix/<version>/index<width>`. The driver continues after failures and
returns a failure status if any configuration fails. To limit build parallelism, for example:

```bash
YAKL_BUILD_JOBS=8 ./test_kokkos_versions.sh
```

### Run selected thatchroof configurations

On thatchroof, create a whitespace-separated list of environment-file and Kokkos-version pairs. Blank lines and lines beginning
with `#` are ignored; each pair runs both index widths. For example, save this as `thatchroof-pairs.txt` in `unit/build`:

```bash
thatchroof_gpu_debug.env 4.7.00
thatchroof_gpu_debug.env 5.2.0
thatchroof_gpu_debug.env 5.3.1
thatchroof_openmp.env 5.3.1
thatchroof_threads.env 5.3.1
```

Run the selected pairs from `unit/build`:

```bash
./test_thatchroof_matrix.sh thatchroof-pairs.txt
```

Each pair is run sequentially with independent build trees under
`unit/build/kokkos-matrix/thatchroof/<environment>/<version>/index<width>`. The driver continues after failures and returns a
failure status if any pair fails. `YAKL_BUILD_JOBS` limits build parallelism. To place the matrix builds elsewhere, set
`YAKL_THATCHROOF_MATRIX_BUILD_ROOT`:

```bash
YAKL_BUILD_JOBS=8 \
YAKL_THATCHROOF_MATRIX_BUILD_ROOT=/tmp/yakl-thatchroof-matrix \
./test_thatchroof_matrix.sh thatchroof-pairs.txt
```

### Run selected Frontier configurations

On a Frontier compute node, use the same pair-list format. This example tests all versions on the debug HIP environment and only
Kokkos 5.3.1 on the other three environments. Save it as `frontier-pairs.txt` in `unit/build`:

```bash
frontier_amd_hip_debug.env 4.7.00
frontier_amd_hip_debug.env 5.2.0
frontier_amd_hip_debug.env 5.3.1
frontier_amd_hip.env 5.3.1
frontier_cpu.env 5.3.1
frontier_openmp.env 5.3.1
```

Run the selected pairs from `unit/build`:

```bash
./test_frontier_matrix.sh frontier-pairs.txt
```

The driver runs only listed pairs, with both index widths for each pair. Builds are isolated under
`unit/build/kokkos-matrix/frontier/<environment>/<version>/index<width>`. Use `YAKL_BUILD_JOBS` to limit build parallelism or
`YAKL_FRONTIER_MATRIX_BUILD_ROOT` to relocate the build trees:

```bash
YAKL_BUILD_JOBS=16 \
YAKL_FRONTIER_MATRIX_BUILD_ROOT="$SCRATCH/yakl-frontier-matrix" \
./test_frontier_matrix.sh frontier-pairs.txt
```

For CUDA builds, the matrix can select toolkits for Kokkos 4.7 and 5.2 through `YAKL_KOKKOS_4_7_CUDA_ROOT` and
`YAKL_KOKKOS_5_2_CUDA_ROOT`; Kokkos 5.3.1 uses the toolchain from the sourced environment. On thatchroof, the GPU-debug
environment uses CUDA 12.2 for Kokkos 4.7 and CUDA 13.3 for Kokkos 5.2. Kokkos 4.7 does not compile against CUDA 13 because
CUDA 13 changed APIs used by that release; Kokkos 5.2's C++20 `mdspan` implementation does not compile under NVCC 12.2.

YAKL supports Kokkos 4.7.00 through the current Kokkos release. Kokkos 4.7.00 is the oldest tested version because it contains
the CUDA `RangePolicy` fixes required for iteration counts above `UINT_MAX`.

## Run one Kokkos version

`cmakescript.sh` defaults to the Kokkos 5.3.1 submodule. Override `Kokkos_HOME` to configure the current build directory against
one specific source tree:

```bash
cd unit/build
source machines/thatchroof/thatchroof_gpu_debug.env
CUDAToolkit_ROOT="$YAKL_KOKKOS_4_7_CUDA_ROOT" \
CUDA_ROOT="$YAKL_KOKKOS_4_7_CUDA_ROOT" \
PATH="$YAKL_KOKKOS_4_7_CUDA_ROOT/bin:$PATH" \
Kokkos_HOME="$PWD/../../external/kokkos-4.7.00" \
./cmakescript.sh
cmake --build . --parallel 8
ctest -V
```

When selecting a CUDA installation outside a machine environment, set it before configuring:

```bash
export CUDAToolkit_ROOT=/usr/local/cuda-12.2
export CUDA_ROOT="$CUDAToolkit_ROOT"
export PATH="$CUDAToolkit_ROOT/bin:$PATH"
```
