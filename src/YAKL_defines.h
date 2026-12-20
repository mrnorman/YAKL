
#pragma once
// Included by YAKL.h

#ifdef KOKKOS_ENABLE_DEBUG_BOUNDS_CHECK
  #ifndef KOKKOS_ENABLE_DEBUG
    #define KOKKOS_ENABLE_DEBUG
  #endif
#endif

#ifdef YAKL_AUTO_PROFILE
  #ifndef YAKL_PROFILE
    #define YAKL_PROFILE
  #endif
#endif

namespace yakl {
  #ifdef KOKKOS_ENABLE_DEBUG
    inline constexpr bool kokkos_debug = true;
  #else
    inline constexpr bool kokkos_debug = false;
  #endif

  #ifdef KOKKOS_ENABLE_DEBUG_BOUNDS_CHECK
    inline constexpr bool kokkos_bounds_debug = true;
  #else
    inline constexpr bool kokkos_bounds_debug = false;
  #endif

  #ifdef YAKL_AUTO_FENCE
    inline constexpr bool yakl_auto_fence = true;
  #else
    inline constexpr bool yakl_auto_fence = false;
  #endif

  #ifdef YAKL_PROFILE
    inline constexpr bool yakl_profile = true;
  #else
    inline constexpr bool yakl_profile = false;
  #endif

  #ifdef YAKL_AUTO_PROFILE
    inline constexpr bool yakl_auto_profile = true;
  #else
    inline constexpr bool yakl_auto_profile = false;
  #endif

  #ifdef HAVE_MPI
    inline constexpr bool have_mpi = true;
  #else
    inline constexpr bool have_mpi = false;
  #endif

  template <std::integral T>
  KOKKOS_INLINE_FUNCTION uindex_t checked_uindex(T value, char const *message) {
    if constexpr (index_bits == 32 || kokkos_debug) {
      if (!std::in_range<uindex_t>(value)) Kokkos::abort(message);
    }
    return static_cast<uindex_t>(value);
  }

  template <std::integral T>
  KOKKOS_INLINE_FUNCTION index_t checked_index(T value, char const *message) {
    if constexpr (index_bits == 32 || kokkos_debug) {
      if (!std::in_range<index_t>(value)) Kokkos::abort(message);
    }
    return static_cast<index_t>(value);
  }

  inline std::string my_basename(const std::string& path) {
      size_t last_slash = path.find_last_of("/\\");
      if (std::string::npos == last_slash) {
          return path;
      }
      return path.substr(last_slash + 1);
  }
}


#define YAKL_AUTO_LABEL() (yakl::my_basename(__FILE__) + std::string(":") + std::to_string(__LINE__)).c_str()
#ifdef KOKKOS_ENABLE_CUDA
namespace yakl {
  template <class T>
  __attribute__((noinline)) T &cuda_capture_reference(T &value) {
    return value;
  }
}
#endif

#if defined(KOKKOS_ENABLE_HIP)
#define YAKL_SCOPE(a,b) auto &a = b
// This is particularly important for HIP backends because the compiler has a habit of
// successfully compiling kernels it knows it cannot launch with the default MaxThreads LaunchBounds.
// The user then gets a confusing error message at runtime with no sense of why it's failing.
// This behavior appears to be getting worse with more recent versions of the HIP compiler, not better.
#ifndef YAKL_DEFAULT_MAX_THREADS
#define YAKL_DEFAULT_MAX_THREADS 256
#endif
#elif defined(KOKKOS_ENABLE_CUDA)
#define YAKL_SCOPE(a,b) auto &a = yakl::cuda_capture_reference(b)
#ifndef YAKL_DEFAULT_MAX_THREADS
#define YAKL_DEFAULT_MAX_THREADS 128
#endif
#else
#define YAKL_SCOPE(a,b) auto &a = std::ref(b).get()
#ifndef YAKL_DEFAULT_MAX_THREADS
#define YAKL_DEFAULT_MAX_THREADS 0
#endif
#endif

namespace yakl {
  #ifdef HAVE_MPI 
    inline bool yakl_mainproc(MPI_Comm comm = MPI_COMM_WORLD) {
      int init;
      MPI_Initialized( &init );
      if (init) {
        int rank;
        MPI_Comm_rank( comm , &rank );
        return rank == 0;
      }
      return true;
    }
  #else
    inline bool yakl_mainproc() { return true; }
  #endif
}
