#ifndef FASTGLM_APPLE_PRODUCTS_H
#define FASTGLM_APPLE_PRODUCTS_H

// Dense matrix products on Macs with Apple silicon. Apple's Accelerate library
// forms large products several times faster than Eigen does. Eigen passes the
// products below (matrix by matrix, matrix by vector, and X'X) through three
// templates; for double precision they are specialized here, so that a large
// product calls Accelerate and a small one keeps Eigen's own code. Results
// agree up to rounding. On other systems this file only includes RcppEigen.
//
// Every source file that uses Eigen includes this header first, because a
// specialization must be visible before the template is used.
//
// By default Accelerate may start threads, and it then ends a process that was
// forked (parallel::mclapply) after a product in the parent. Its single-thread
// mode does not. That mode is set per thread around each call and restored
// afterwards, so other packages keep their setting. The function that sets it
// exists since macOS 15; it is looked up at run time, and without it all
// products stay with Eigen. FASTGLM_ACCELERATE=0 also keeps them there.

#include <RcppEigen.h>

#if defined(__APPLE__) && defined(__aarch64__)
#include <atomic>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <pthread.h>
#include <signal.h>

namespace fglm {
namespace apple {

struct Library {
  typedef void (*Gemm)(const char*, const char*, const int*, const int*, const int*, const double*, const double*,
                       const int*, const double*, const int*, const double*, double*, const int*);
  typedef void (*Gemv)(const char*, const int*, const int*, const double*, const double*, const int*, const double*,
                       const int*, const double*, double*, const int*);
  typedef void (*Syrk)(const char*, const char*, const int*, const int*, const double*, const double*, const int*,
                       const double*, double*, const int*);
  Gemm gemm = nullptr;
  Gemv gemv = nullptr;
  Syrk syrk = nullptr;
  int (*set_threading)(unsigned) = nullptr;
  unsigned (*get_threading)() = nullptr;
  bool found = false;
  std::atomic<bool> on{false};

  Library() {
    void* h = dlopen("/System/Library/Frameworks/Accelerate.framework/Accelerate", RTLD_LAZY | RTLD_LOCAL);
    if (!h) return;
    gemm = reinterpret_cast<Gemm>(dlsym(h, "dgemm_"));
    gemv = reinterpret_cast<Gemv>(dlsym(h, "dgemv_"));
    syrk = reinterpret_cast<Syrk>(dlsym(h, "dsyrk_"));
    set_threading = reinterpret_cast<int (*)(unsigned)>(dlsym(h, "BLASSetThreading"));
    get_threading = reinterpret_cast<unsigned (*)()>(dlsym(h, "BLASGetThreading"));
    found = gemm && gemv && syrk && set_threading && get_threading;
    const char* e = std::getenv("FASTGLM_ACCELERATE");
    on = found && !(e && std::strcmp(e, "0") == 0);
  }
};

inline Library& library() {
  static Library lib;
  return lib;
}

// Single-thread mode for the calls made while this object exists. Signals are
// held back for that time: on recent chips a signal handler that interrupts
// Accelerate (such as the timer of Rprof) starts in a processor mode in which
// ordinary instructions are illegal, which ends R. They are delivered
// afterwards. Signals raised by an error in the call itself stay enabled.
struct Call {
  const Library& lib;
  const unsigned before;
  sigset_t mask;
  explicit Call(const Library& l) : lib(l), before(l.get_threading()) {
    sigset_t block;
    sigfillset(&block);
    for (int s : {SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGTRAP, SIGABRT}) sigdelset(&block, s);
    pthread_sigmask(SIG_BLOCK, &block, &mask);
    lib.set_threading(1u);
  }
  ~Call() {
    lib.set_threading(before);
    pthread_sigmask(SIG_SETMASK, &mask, nullptr);
  }
  Call(const Call&) = delete;
  Call& operator=(const Call&) = delete;
};

inline bool fits(Eigen::Index a) { return a <= INT_MAX; }

// Sizes from which Accelerate was faster in timings on Apple silicon.
inline bool use_gemm(Eigen::Index m, Eigen::Index n, Eigen::Index k, Eigen::Index lda, Eigen::Index ldb, Eigen::Index ldc) {
  return m >= 16 && k >= 16 && double(m) * n * k >= 50000.0 && fits(m) && fits(n) && fits(k) && fits(lda) && fits(ldb) &&
         fits(ldc) && library().on.load(std::memory_order_relaxed);
}
inline bool use_gemv(Eigen::Index m, Eigen::Index n, Eigen::Index lda, Eigen::Index incx, Eigen::Index incy) {
  return m >= 10 && n >= 10 && double(m) * n >= 15000.0 && fits(m) && fits(n) && fits(lda) && fits(incx) && fits(incy) &&
         library().on.load(std::memory_order_relaxed);
}
inline bool use_syrk(Eigen::Index n, Eigen::Index k, Eigen::Index lda, Eigen::Index ldc) {
  return n >= 48 && double(n) * n * k >= 65536.0 && fits(n) && fits(k) && fits(lda) && fits(ldc) &&
         library().on.load(std::memory_order_relaxed);
}

}  // namespace apple
}  // namespace fglm

namespace Eigen {
namespace internal {

// Eigen's flags for a conjugated factor are false for real numbers. The general
// template, which this specialization hides, is reached with the first flag set;
// conjugation of a real number changes nothing.
template <int LhsOrder, int RhsOrder, bool ConjRhs>
struct general_matrix_matrix_product<Eigen::Index, double, LhsOrder, false, double, RhsOrder, ConjRhs, ColMajor, 1> {
  typedef gebp_traits<double, double> Traits;
  static void run(Eigen::Index rows, Eigen::Index cols, Eigen::Index depth, const double* lhs, Eigen::Index lda,
                  const double* rhs, Eigen::Index ldb, double* res, Eigen::Index incr, Eigen::Index ldc, double alpha,
                  level3_blocking<double, double>& blocking, GemmParallelInfo<Eigen::Index>* = 0) {
    if (fglm::apple::use_gemm(rows, cols, depth, lda, ldb, ldc)) {
      const fglm::apple::Library& lib = fglm::apple::library();
      const fglm::apple::Call call(lib);
      const char ta = LhsOrder == RowMajor ? 'T' : 'N', tb = RhsOrder == RowMajor ? 'T' : 'N';
      const int m = int(rows), n = int(cols), k = int(depth), a = int(lda), b = int(ldb), c = int(ldc);
      const double beta = 1.0;
      lib.gemm(&ta, &tb, &m, &n, &k, &alpha, lhs, &a, rhs, &b, &beta, res, &c);
      return;
    }
    general_matrix_matrix_product<Eigen::Index, double, LhsOrder, true, double, RhsOrder, ConjRhs, ColMajor, 1>::run(
        rows, cols, depth, lhs, lda, rhs, ldb, res, incr, ldc, alpha, blocking, 0);
  }
};

// Lower or upper triangle of a product. Accelerate is used for U U' and U'U.
template <int LhsOrder, bool ConjLhs, int RhsOrder, bool ConjRhs, int UpLo>
struct general_matrix_matrix_triangular_product<Eigen::Index, double, LhsOrder, ConjLhs, double, RhsOrder, ConjRhs,
                                                ColMajor, 1, UpLo, Specialized> {
  static EIGEN_STRONG_INLINE void run(Eigen::Index size, Eigen::Index depth, const double* lhs, Eigen::Index lda,
                                      const double* rhs, Eigen::Index ldb, double* res, Eigen::Index incr,
                                      Eigen::Index ldc, const double& alpha, level3_blocking<double, double>& blocking) {
    if (lhs == rhs && lda == ldb && LhsOrder != RhsOrder && (UpLo == Lower || UpLo == Upper) &&
        fglm::apple::use_syrk(size, depth, lda, ldc)) {
      const fglm::apple::Library& lib = fglm::apple::library();
      const fglm::apple::Call call(lib);
      const char uplo = UpLo == Lower ? 'L' : 'U', trans = LhsOrder == RowMajor ? 'T' : 'N';
      const int n = int(size), k = int(depth), a = int(lda), c = int(ldc);
      const double beta = 1.0;
      lib.syrk(&uplo, &trans, &n, &k, &alpha, lhs, &a, &beta, res, &c);
      return;
    }
    general_matrix_matrix_triangular_product<Eigen::Index, double, LhsOrder, ConjLhs, double, RhsOrder, ConjRhs, ColMajor,
                                             1, UpLo, BuiltIn>::run(size, depth, lhs, lda, rhs, ldb, res, incr, ldc, alpha,
                                                                    blocking);
  }
};

template <bool ConjLhs, bool ConjRhs>
struct general_matrix_vector_product<Eigen::Index, double, const_blas_data_mapper<double, Eigen::Index, ColMajor>, ColMajor,
                                     ConjLhs, double, const_blas_data_mapper<double, Eigen::Index, RowMajor>, ConjRhs,
                                     Specialized> {
  typedef const_blas_data_mapper<double, Eigen::Index, ColMajor> Lhs;
  typedef const_blas_data_mapper<double, Eigen::Index, RowMajor> Rhs;
  static void run(Eigen::Index rows, Eigen::Index cols, const Lhs& lhs, const Rhs& rhs, double* res, Eigen::Index incr,
                  double alpha) {
    if (fglm::apple::use_gemv(rows, cols, lhs.stride(), rhs.stride(), incr)) {
      const fglm::apple::Library& lib = fglm::apple::library();
      const fglm::apple::Call call(lib);
      const char trans = 'N';
      const int m = int(rows), n = int(cols), a = int(lhs.stride()), ix = int(rhs.stride()), iy = int(incr);
      const double beta = 1.0;
      lib.gemv(&trans, &m, &n, &alpha, lhs.data(), &a, rhs.data(), &ix, &beta, res, &iy);
      return;
    }
    general_matrix_vector_product<Eigen::Index, double, Lhs, ColMajor, ConjLhs, double, Rhs, ConjRhs, BuiltIn>::run(
        rows, cols, lhs, rhs, res, incr, alpha);
  }
};

template <bool ConjLhs, bool ConjRhs>
struct general_matrix_vector_product<Eigen::Index, double, const_blas_data_mapper<double, Eigen::Index, RowMajor>, RowMajor,
                                     ConjLhs, double, const_blas_data_mapper<double, Eigen::Index, ColMajor>, ConjRhs,
                                     Specialized> {
  typedef const_blas_data_mapper<double, Eigen::Index, RowMajor> Lhs;
  typedef const_blas_data_mapper<double, Eigen::Index, ColMajor> Rhs;
  static void run(Eigen::Index rows, Eigen::Index cols, const Lhs& lhs, const Rhs& rhs, double* res, Eigen::Index incr,
                  double alpha) {
    if (fglm::apple::use_gemv(rows, cols, lhs.stride(), rhs.stride(), incr)) {
      const fglm::apple::Library& lib = fglm::apple::library();
      const fglm::apple::Call call(lib);
      const char trans = 'T';
      const int m = int(cols), n = int(rows), a = int(lhs.stride()), ix = 1, iy = int(incr);
      const double beta = 1.0;
      lib.gemv(&trans, &m, &n, &alpha, lhs.data(), &a, rhs.data(), &ix, &beta, res, &iy);
      return;
    }
    general_matrix_vector_product<Eigen::Index, double, Lhs, RowMajor, ConjLhs, double, Rhs, ConjRhs, BuiltIn>::run(
        rows, cols, lhs, rhs, res, incr, alpha);
  }
};

}  // namespace internal
}  // namespace Eigen
#endif  // Apple silicon

#endif  // FASTGLM_APPLE_PRODUCTS_H
