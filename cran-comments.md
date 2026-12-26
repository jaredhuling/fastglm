## Update to 'fastglm' 0.1.6

This update follows 0.1.5 (published 2026-12-07) closely because it corrects an
error that can make a user's R session wait forever. On Linux, and wherever
else the package is built with GCC, a forked worker (for example of
`parallel::mclapply()`) could hang when it used more than one OpenMP thread
after its parent process had used threads. The thread pool of GCC's OpenMP
runtime does not survive a fork. This could occur with the default settings of
fastglm when another package had used OpenMP threads in the parent. Forked
workers now use one thread in such builds. Several of the packages that depend
on fastglm use forked workers, so we think users should receive the correction
promptly.

The update also

* resolves the NOTE "Please ensure forceSymbols = TRUE in dynlib 'fastglm'" in
  the CRAN checks of 0.1.5 on r-devel-linux-x86_64-fedora-clang and
  r-devel-linux-x86_64-fedora-gcc. The routines are now called through their
  registered symbols only, and `R_forceSymbols()` is called at load time;
* corrects `drop1()` and related comparisons, which failed in R 4.4 and earlier
  when no term was left in the model;
* requires Rcpp (>= 1.0.13), because the package does not compile with earlier
  versions;
* no longer links to the BLAS, LAPACK, and Fortran libraries, which the package
  does not use.

There are no changes to the interface.

## Test environments

* local macOS (aarch64), R 4.5.1
* GitHub Actions: macOS (R 4.6.2), Windows (R 4.6.2), and Ubuntu (R-devel,
  4.6.2, 4.4.3, 4.3.3, and 4.2.3)
* Linux (aarch64) containers with R 4.4.3 and R 4.1.3

## R CMD check results

0 errors | 0 warnings | 0 notes with current R on macOS, Windows, and Ubuntu

On Ubuntu with R 4.4.3 and earlier, one NOTE reports the installed size of the
compiled library. The submission will note that 0.1.5 was published on
2026-12-07; the reason for the quick update is given above.

As for 0.1.5, the tests on CRAN run only the core test files; the full suite of
about 15000 tests runs when NOT_CRAN is "true", as in the environments above.

## Reverse dependencies

We ran R CMD check with this version on all 21 reverse dependencies (12 that
depend on, import, or link to fastglm and 9 that suggest it).

* We saw 0 new problems
* We failed to check 0 packages

One package, registr, has a test failure that also occurs with fastglm 0.1.5.
Its test calls `purrr::cross_df()`, which is now defunct in purrr.
