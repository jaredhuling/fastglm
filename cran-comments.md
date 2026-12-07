## Resubmission

The first submission of 0.1.5 had one NOTE on r-devel-windows-x86_64:
"Overall checktime 16 min > 10 min". Seven of those minutes were the test
suite. On CRAN the tests now run only the core test files (about 1500 tests
covering fitting, convergence, the families, sparse, big.matrix and streamed
data, and the count, ordinal, and multinomial models); the full suite of about
15000 tests runs when NOT_CRAN is "true". Locally the tests as run on CRAN
now take 5 seconds instead of about 80.

## Update to 'fastglm' 0.1.5

This update follows 0.1.4 (published 2026-11-11) closely for two reasons.

First, it fixes the significant warnings in the CRAN check of 0.1.4 on
r-devel-linux-x86_64-fedora-gcc. With 'RcppEigen' 0.5.0 (Eigen 5),
`Eigen::BDCSVD::compute(x, options)` is deprecated, and fastglm called it in
`inst/include/glm.h`. The options are now passed as a class template parameter
under Eigen 5, and the call is unchanged under Eigen 3.4. The package installs
without deprecation warnings with both 'RcppEigen' 0.3.4.0.2 and 0.5.0.1-1.

Second, it corrects fits that could be reported as converged when they were
not at the maximum of the likelihood, so that earlier versions could return
incorrect estimates without a warning. We think users should receive the
correction promptly; the change log in NEWS.md lists each case.

* Convergence is now reported only when the predicted improvement from one
  more step (the Fisher or Newton decrement) is negligible, rather than when
  the last step changed little. Previously a step shortened to nothing could
  be reported as converged away from the maximum, for dense, sparse, and
  streamed generalized linear models, the zero-truncated count models, and
  bias-reduced fits.
* Models whose maximum lies on the boundary of the valid region (for example
  an identity or square-root link with a fitted mean of zero, or a fitted
  probability of one under a log link) now reach that maximum and report
  `convergence.reason = "converged_boundary"` with a warning.
* Negative binomial, hurdle, zero-inflated, and partial proportional odds
  models use the same rule for their outer iterations; negative binomial fits
  can return `theta = Inf` (the Poisson limit) when the likelihood is highest
  there, and a rounding error that could push the zero-inflated negative
  binomial `theta` to its upper bound is fixed.
* A new vignette, `stability-fastglm`, documents these checks with a
  prespecified simulation study; it replaces two earlier vignettes.

Results change only where earlier versions stopped before the maximum, did
not converge, or failed with an error; fits that converged at the maximum are
unchanged within the convergence tolerance.

## Test environments

* local macOS (aarch64), R 4.5.1, with 'RcppEigen' 0.3.4.0.2 and 0.5.0.1-1
* win-builder: R-devel (2026-11-17 r90926) and R-release (4.6.2)
* R-hub: Linux (R-devel), Windows (R-devel), macOS arm64 (R-devel), and M1
  sanitizers, with 'RcppEigen' 0.3.4.0.2; gcc 16, clang-asan, and
  clang-ubsan, with 'RcppEigen' 0.5.0.1-1; and valgrind

## R CMD check results

0 errors | 0 warnings | 0 notes

The submission will note that 0.1.4 was published on 2026-11-11; the reasons
for the quick update are given above. The sanitizer builds report no runtime
errors. Under valgrind the examples report no memory errors or leaks; the tests
exceeded the 6-hour limit of the R-hub valgrind job before finishing.

## Reverse dependencies

We checked all 18 reverse dependencies (12 that depend on, import, or link to
fastglm and 6 that suggest it), comparing R CMD check results with 0.1.4 and
with this version.

* We saw 0 new problems
* We failed to check 0 packages
