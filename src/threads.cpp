#include "apple_products.h"
#include <RcppEigen.h>
#include <R_ext/Rdynload.h>
#include "parallel_reduce.h"
#include "trace.h"

// Runs when the library is loaded. Compiled routines can then be called only by
// their registered R objects and not by character strings.
// [[Rcpp::init]]
void fastglm_force_symbols(DllInfo *dll)
{
    R_forceSymbols(dll, TRUE);
}

// Sets the package thread setting for the current process and returns the
// previous setting in effect (1 in a forked child that had not set its own).
// A value below 1 is stored as 1, and a serial build always stores 1.
// [[Rcpp::export]]
int fastglm_set_threads_cpp(int n)
{
    const int prev = fglm_par::effective_thread_setting();
    if (n == NA_INTEGER || n < 1 || !fglm_par::has_openmp()) n = 1;
    fglm_par::set_thread_setting(n);
    return prev;
}

// Whether large matrix products use Apple's Accelerate library, and optionally a
// new setting. NA in `on` changes nothing. Returns the previous setting, or NA
// if the library is not available. Used by the tests.
// [[Rcpp::export]]
Rcpp::LogicalVector fastglm_apple_products_cpp(Rcpp::LogicalVector on)
{
#if defined(__APPLE__) && defined(__aarch64__)
    fglm::apple::Library& l = fglm::apple::library();
    if (!l.found) return Rcpp::LogicalVector::create(NA_LOGICAL);
    const bool before = l.on;
    if (on[0] != NA_LOGICAL) l.on = on[0] != 0;
    return Rcpp::LogicalVector::create(before);
#else
    return Rcpp::LogicalVector::create(NA_LOGICAL);
#endif
}

// Records the process that loads the package; in_fork is true when that
// process is itself a forked child. Called once, by .onLoad.
// [[Rcpp::export]]
void fastglm_note_load_cpp(bool in_fork)
{
    fglm_par::note_load_process(in_fork);
}

// The limit on the number of threads in use at once: 1 in a forked child
// whose OpenMP runtime cannot start threads safely, otherwise the runtime's
// limit (set by OMP_THREAD_LIMIT; a large default when unset), or NA on a
// serial build. A team larger than the limit cannot be formed.
// [[Rcpp::export]]
int fastglm_thread_limit_cpp()
{
#ifdef _OPENMP
    if (fglm_par::fork_needs_one_thread()) return 1;
    const int lim = omp_get_thread_limit();
    if (lim >= 1) return lim;
#endif
    return NA_INTEGER;
}

// [[Rcpp::export]]
bool fastglm_has_openmp_cpp()
{
    return fglm_par::has_openmp();
}

// The number of logical processors available to OpenMP, or 1 on a serial
// build.
// [[Rcpp::export]]
int fastglm_logical_cores_cpp()
{
#ifdef _OPENMP
    return omp_get_num_procs();
#else
    return 1;
#endif
}

// Sets the package trace flag and returns the previous value. When restart
// is true and the trace is switched on from off, the start time of the
// traced fit is set to now; restoring a previous setting passes
// restart = false, so a nested call does not move the start of the outer
// fit.
// [[Rcpp::export]]
bool fastglm_set_trace_cpp(bool on, bool restart = true)
{
    const bool prev = fglm_trace::trace_setting();
    if (on && !prev && restart) fglm_trace::trace_start() = fglm_trace::clock::now();
    fglm_trace::trace_setting() = on;
    return prev;
}

// [[Rcpp::export]]
bool fastglm_trace_on_cpp()
{
    return fglm_trace::trace_setting();
}

// One trace line in the common format, for iteration loops written in R.
// [[Rcpp::export]]
void fastglm_trace_line_cpp(int iter, int passes, double criterion, int halvings,
                            std::string label)
{
    fglm_trace::Tracer().iteration(iter, passes, criterion, halvings, label.c_str());
}
