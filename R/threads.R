#' Number of threads used by fastglm
#'
#' Reports or sets the number of OpenMP threads that fastglm uses for its
#' compiled computations in this session. Results do not depend on the
#' number of threads.
#'
#' Results are identical, not merely close, for every number of threads. The
#' rows are divided into blocks whose size is set by the dimensions of the
#' problem and by block-size settings (a \code{block.size} argument, the
#' blocks of a source, or the \code{FASTGLM_CHUNK_ROWS} environment
#' variable), never by the number of threads, and the block sums are added
#' in a fixed order: into 8 fixed partial sums when the accumulated matrix
#' has at most 1024 rows, and in column tiles of width 64 above that.
#' Changing a block-size setting can therefore change results at the level of
#' rounding error.
#'
#' Threaded computations include the weighted cross products, linear
#' predictors, and native family evaluations of dense, sparse,
#' \code{big.matrix}, and streamed GLM fits with the Cholesky methods; the
#' count, zero-inflated, hurdle, and two-part models; and the multinomial
#' and ordinal engines. The following run on one thread: dense GLM fits of
#' \code{\link{fastglm}} and \code{\link{fastglmPure}} with a QR or SVD method
#' (\code{method} 0, 1, 4, and 5), including the default \code{method = 0}
#' (pivoted QR), so a dense fit is threaded only with \code{method = 2} or
#' \code{3} (or \code{"auto"}); the evaluation of calculations
#' that use R's distribution functions (such as probit links), the functions
#' of families written in R, sparse Cholesky factorizations, and the reading
#' of source blocks; the cross products of probit fits and of fits with
#' families written in R are still threaded. Small
#' fits with a single row block also run on one thread. Worker processes of
#' \code{\link{fastglm_bootstrap}} and \code{\link{fastglm_batch}} use one
#' thread each.
#'
#' On Macs with Apple silicon and macOS 15 or later, large matrix products are
#' computed by Apple's Accelerate library, which is several times faster for
#' them than the code used elsewhere. The results are identical for every number
#' of threads there as well, but they differ from those of other computers by
#' rounding error. The environment variable \code{FASTGLM_ACCELERATE=0}, set
#' before the package is loaded, turns this off.
#'
#' The default is half the physical cores (half the logical cores when the
#' physical count is unavailable), at most 8 and at least 1. It is reduced to
#' the values of the environment variables \code{OMP_THREAD_LIMIT} and
#' \code{OMP_NUM_THREADS} when they are set, and to at most 2 during
#' \code{R CMD check} (when \code{_R_CHECK_PACKAGE_NAME_} is set, or when
#' \code{_R_CHECK_LIMIT_CORES_} is set to anything other than \code{"false"}).
#'
#' A requested count is reduced to the number of logical cores, to the OpenMP
#' thread limit (\code{OMP_THREAD_LIMIT}), and to at most 2 during
#' \code{R CMD check}; a fit records the reduced count. The OpenMP runtime
#' reads \code{OMP_THREAD_LIMIT} once, when it starts, so the variable must be
#' set before R starts (for example in \code{.Renviron} or the shell), not with
#' \code{Sys.setenv()} during the session. When the package was
#' built without OpenMP, fastglm always uses 1 thread and a request for more
#' warns once per session.
#'
#' A process made by \code{fork()}, such as a worker of
#' \code{parallel::mclapply()}, \code{future}'s multicore plan, or
#' \code{doMC}, uses 1 thread, whatever the setting of the process that
#' forked it, so that processes and threads do not multiply. The worker's
#' session setting is 1 unless \code{fastglm_threads(n)} is called in the
#' worker (\code{options(fastglm.threads = )} inherited from the parent is
#' ignored); a fit run there with a \code{threads} argument uses that count
#' for the fit itself. This applies when fastglm was loaded before
#' the fork; a worker that first loads fastglm itself uses the default count.
#' When fastglm was built with GCC, as it usually is on Linux, a forked worker
#' always uses 1 thread and reduces any larger request to 1, because GCC's
#' OpenMP library can wait forever when a forked process starts threads after
#' its parent has used them.
#' Workers of a socket (PSOCK) cluster are new R
#' sessions and use the default count unless they call
#' \code{fastglm_threads(1)}.
#'
#' The setting is stored in \code{options(fastglm.threads = )}, which can also be
#' set before the package is loaded.
#'
#' Functions applied to a fitted model (for example \code{predict()},
#' \code{vcov()}, \code{confint()}, score and proportional-odds tests, and
#' refits for \code{anova()} and \code{drop1()}) use the fit's \code{threads},
#' but not more than the session setting at the time of the call: after
#' \code{fastglm_threads(1)} they use 1 thread, and in a forked worker they use
#' 1 thread unless \code{fastglm_threads(n)} is called in the worker (always 1
#' thread there on a GCC build).
#'
#' A fit holds its thread setting for the whole call and then restores the
#' session setting, so a call to \code{fastglm_threads()} made during a fit (for
#' example from a \code{\link{fastglm_source}} callback) is undone when the fit
#' returns.
#'
#' @param n \code{NULL} to report the current setting, or a single positive whole
#'   number of threads to use.
#'
#' @return A list with elements \code{threads} (the effective number of threads),
#'   \code{default} (the default number of threads), \code{openmp} (whether the package
#'   was built with OpenMP), and \code{logical.cores} (the number of logical
#'   cores). The list is returned visibly when \code{n} is \code{NULL} and invisibly
#'   when \code{n} sets the count.
#'
#' @examples
#' fastglm_threads()
#' old <- fastglm_threads(1)
#' fastglm_threads(old$threads)
#' @export
fastglm_threads <- function(n = NULL)
{
    if (is.null(n))
        return(.fastglm_threads_info(.fastglm_resolve_threads(NULL)))
    eff <- .fastglm_resolve_threads(n, name = "n")
    options(fastglm.threads = eff)
    .fastglm_state$pid <- Sys.getpid()
    fastglm_set_threads_cpp(eff)
    invisible(.fastglm_threads_info(eff))
}

.fastglm_threads_info <- function(threads)
{
    list(threads       = threads,
         default       = if (fastglm_has_openmp_cpp()) .fastglm_default_threads() else 1L,
         openmp        = fastglm_has_openmp_cpp(),
         logical.cores = .fastglm_logical_cores())
}

.fastglm_state <- new.env(parent = emptyenv())

.fastglm_logical_cores <- function()
{
    n <- if (fastglm_has_openmp_cpp()) fastglm_logical_cores_cpp()
         else parallel::detectCores(logical = TRUE)
    n <- suppressWarnings(as.integer(n))
    if (length(n) != 1L || is.na(n) || n < 1L) 1L else n
}

## A single positive whole number, or NA_integer_ when x is not one.
.fastglm_as_count <- function(x)
{
    if (is.character(x)) x <- strsplit(x, ",", fixed = TRUE)[[1L]][1L]
    x <- suppressWarnings(as.numeric(x))
    if (length(x) != 1L || is.na(x) || !is.finite(x) || x < 1 || x != floor(x))
        return(NA_integer_)
    as.integer(min(x, .Machine$integer.max))
}

## Applies the R CMD check cap (at most 2 threads) to n: when
## _R_CHECK_LIMIT_CORES_ is set to anything other than "false" (R CMD check
## --as-cran sets it) or _R_CHECK_PACKAGE_NAME_ is non-empty (every
## R CMD check sets it; testthat's is_checking() uses it too).
.fastglm_check_cap <- function(n, limit = Sys.getenv("_R_CHECK_LIMIT_CORES_", ""),
                               package = Sys.getenv("_R_CHECK_PACKAGE_NAME_", ""))
{
    n <- as.integer(n)
    set <- function(v) length(v) == 1L && !is.na(v) && nzchar(v)
    if ((set(limit) && !identical(tolower(limit), "false")) || set(package))
        n <- min(n, 2L)
    n
}

## The OpenMP runtime's thread limit (OMP_THREAD_LIMIT), 1 in a forked worker
## of a GCC build, or NA when there is none to apply (a serial build). A team
## cannot be larger.
.fastglm_thread_limit <- function()
{
    lim <- suppressWarnings(as.integer(fastglm_thread_limit_cpp()))
    if (length(lim) != 1L || is.na(lim) || lim < 1L) NA_integer_ else lim
}

## parallel::detectCores(), cached for the session: on some platforms it
## starts a subprocess (about 10 ms), which would otherwise be paid by every
## fit that uses the default thread count.
.fastglm_detected_cores <- function(logical = TRUE)
{
    key <- if (logical) "cores_logical" else "cores_physical"
    if (is.null(.fastglm_state[[key]]))
        assign(key, parallel::detectCores(logical = logical), envir = .fastglm_state)
    .fastglm_state[[key]]
}

## The default thread count. The inputs are arguments so that the rule can be
## tested; env is a named list of environment variables, where a missing or
## empty entry means the variable is unset.
.fastglm_default_threads <- function(
    physical = .fastglm_detected_cores(logical = FALSE),
    logical  = .fastglm_detected_cores(logical = TRUE),
    env      = as.list(Sys.getenv(c("OMP_THREAD_LIMIT", "OMP_NUM_THREADS",
                                    "_R_CHECK_LIMIT_CORES_", "_R_CHECK_PACKAGE_NAME_"),
                                  unset = "")))
{
    physical <- .fastglm_as_count(physical)
    logical  <- .fastglm_as_count(logical)
    base <- if (!is.na(physical)) physical else logical
    n <- if (is.na(base)) 1L else as.integer(base %/% 2L)
    n <- max(1L, min(8L, n))
    for (var in c("OMP_THREAD_LIMIT", "OMP_NUM_THREADS")) {
        lim <- .fastglm_as_count(if (is.null(env[[var]])) NA else env[[var]])
        if (!is.na(lim)) n <- min(n, lim)
    }
    chk <- env[["_R_CHECK_LIMIT_CORES_"]]
    pkg <- env[["_R_CHECK_PACKAGE_NAME_"]]
    n <- .fastglm_check_cap(n, if (is.null(chk)) "" else chk, if (is.null(pkg)) "" else pkg)
    if (!is.na(logical)) n <- min(n, logical)
    max(1L, as.integer(n))
}

## The effective thread count for a request. NULL means the session setting
## (options(fastglm.threads), else the default), which is 1 in a process
## forked from the one that loaded the package or last set the count (for
## example an mclapply worker) until fastglm_threads(n) or a fit's own
## request sets it there. An explicit request must be a single positive whole
## number. Either is reduced to the logical cores, to the OpenMP thread limit
## (a larger team cannot be formed; libomp would warn and use fewer), and by
## the R CMD check cap, and is 1 on a serial build (warning once per session
## when more was requested).
.fastglm_resolve_threads <- function(threads = NULL, name = "threads")
{
    explicit <- !is.null(threads)
    if (explicit) {
        n <- if (is.numeric(threads)) .fastglm_as_count(threads) else NA_integer_
        if (is.na(n))
            stop(sprintf("'%s' must be a positive integer", name), call. = FALSE)
    } else {
        if (!identical(.fastglm_state$pid, Sys.getpid())) {
            ## A forked child: the option and the C++ setting were inherited.
            n <- 1L
        } else {
            ## A malformed option falls back to the default rather than erroring.
            opt <- getOption("fastglm.threads")
            n <- if (is.null(opt)) NA_integer_ else .fastglm_as_count(opt)
            if (is.na(n)) n <- .fastglm_default_threads()
        }
    }
    if (!fastglm_has_openmp_cpp()) {
        if (explicit && n > 1L && !isTRUE(.fastglm_state$warned_serial)) {
            .fastglm_state$warned_serial <- TRUE
            warning("fastglm was built without OpenMP; using 1 thread", call. = FALSE)
        }
        return(1L)
    }
    n <- min(n, .fastglm_logical_cores())
    lim <- .fastglm_thread_limit()
    if (!is.na(lim)) n <- min(n, lim)
    max(1L, .fastglm_check_cap(n))
}

## Sets the C++ thread setting for the duration of a call and returns a
## function that restores the previous setting. Callers use
## restore <- .fastglm_with_threads(threads); on.exit(restore(), add = TRUE)
## resolved = TRUE: threads is already the result of .fastglm_resolve_threads().
.fastglm_with_threads <- function(threads = NULL, resolved = FALSE)
{
    eff <- if (resolved) threads else .fastglm_resolve_threads(threads)
    prev <- fastglm_set_threads_cpp(eff)
    function() invisible(fastglm_set_threads_cpp(prev))
}

## Sets the thread count for everything an entry point runs: the C++ setting
## and options(fastglm.threads), so that fits it calls with threads = NULL
## (pilot fits, component fits, refits) use the same count. Returns a list
## with the effective count (threads) and a function (restore) that restores
## both settings. Callers use
##   scope <- .fastglm_scope_threads(threads); on.exit(scope$restore(), add = TRUE)
## and keep the scope until every pass of the fit, including any finishing
## pass, has run.
.fastglm_scope_threads <- function(threads = NULL)
{
    eff <- .fastglm_resolve_threads(threads)
    old <- options(fastglm.threads = eff)
    ## In a forked child the scope's count holds for the fits it runs; the
    ## process record is restored with the option.
    old.pid <- .fastglm_state$pid
    .fastglm_state$pid <- Sys.getpid()
    prev <- fastglm_set_threads_cpp(eff)
    list(threads = eff,
         restore = function() {
             fastglm_set_threads_cpp(prev)
             .fastglm_state$pid <- old.pid
             options(old)
             invisible(NULL)
         })
}

## The thread scope of a function applied to a fitted model (prediction,
## covariance, tests, profiles, refits): see .fastglm_fit_threads. Callers use
##   scope <- .fastglm_scope_fit_threads(object); on.exit(scope$restore(), add = TRUE)
.fastglm_scope_fit_threads <- function(object)
{
    .fastglm_scope_threads(.fastglm_fit_threads(object))
}

## The thread count for work on a fitted model: the smaller of the fit's
## recorded threads and the session setting resolved now, so that after
## fastglm_threads(1) such work uses 1 thread. The session setting is 1 in a
## forked worker unless fastglm_threads(n) was called there, and 1 on a
## serial build; the fit's count is never resolved as a request, so a fit
## that recorded more threads than this build allows gives no warning.
.fastglm_fit_threads <- function(object)
{
    session <- .fastglm_resolve_threads(NULL)
    own <- tryCatch(object[["threads"]], error = function(e) NULL)
    own <- if (is.null(own)) NA_integer_ else .fastglm_as_count(own)
    if (is.na(own)) session else min(own, session)
}

## Wraps fun so that it first sets one thread for the session; used for
## forked worker processes (parallel::mclapply), which inherit the parent's
## setting. The parent's setting is not changed.
.fastglm_one_thread <- function(fun)
{
    force(fun)
    function(...) {
        fastglm_threads(1L)
        fun(...)
    }
}

## The trace flag for a call: trace when it is given (TRUE or FALSE),
## otherwise options(fastglm.trace), which defaults to TRUE only for a
## streamed fit in an interactive session that is not knitting a document
## (so it is off in knitr, even when knitting from an interactive session,
## and in tests and Rscript).
.fastglm_resolve_trace <- function(trace = NULL, streamed = FALSE, name = "trace")
{
    if (!is.null(trace)) {
        if (!is.logical(trace) || length(trace) != 1L || is.na(trace))
            stop(sprintf("'%s' must be TRUE, FALSE, or NULL", name), call. = FALSE)
        return(isTRUE(trace))
    }
    isTRUE(getOption("fastglm.trace", streamed && interactive() &&
                                      !isTRUE(getOption("knitr.in.progress"))))
}

## Sets the C++ trace flag for everything an entry point runs and returns a
## list with the effective flag (trace) and a function (restore) that
## restores the previous flag and options(fastglm.trace). For the duration
## of the call, options(fastglm.trace) is FALSE, so that the fits an entry
## point runs internally with trace = NULL (pilot fits, refits, component
## fits) print nothing; with nested = TRUE it is the effective flag instead,
## for entry points whose iterations are those of the fits they call (the
## components of a two-part model). Callers use
##   tr <- .fastglm_scope_trace(trace, streamed); on.exit(tr$restore(), add = TRUE)
.fastglm_scope_trace <- function(trace = NULL, streamed = FALSE, nested = FALSE)
{
    eff <- .fastglm_resolve_trace(trace, streamed)
    old <- options(fastglm.trace = if (nested) eff else FALSE)
    prev <- fastglm_set_trace_cpp(eff)
    list(trace = eff,
         restore = function() {
             fastglm_set_trace_cpp(prev, FALSE)
             options(old)
             invisible(NULL)
         })
}

## Evaluates expr with the trace off (an internal fit whose iterations are
## not those of the traced fit), restoring the flag afterwards.
.fastglm_untraced <- function(expr)
{
    prev <- fastglm_set_trace_cpp(FALSE)
    on.exit(fastglm_set_trace_cpp(prev, FALSE), add = TRUE)
    expr
}

## One trace line in the common format from an iteration loop written in R;
## prints only when the trace is on.
.fastglm_trace_line <- function(iter, passes, criterion, halvings = 0L, label = "deviance")
{
    fastglm_trace_line_cpp(as.integer(iter), as.integer(passes), as.numeric(criterion),
                           as.integer(halvings), label)
    invisible(NULL)
}
