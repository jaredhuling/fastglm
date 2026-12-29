# Large matrix products use the Accelerate library on Macs with Apple silicon
# (src/apple_products.h). fastglm_apple_products_cpp() is NA elsewhere.
apple <- function(on = NA) fastglm:::fastglm_apple_products_cpp(on)
with_apple <- function(on, code) { before <- apple(on); on.exit(apple(before)); force(code) }
apple_data <- function(n = 5000, p = 90, seed = 20270103) {
    set.seed(seed); x <- cbind(1, matrix(rnorm(n * (p - 1)), n)); eta <- drop(x[, 1:6] %*% rep(0.25, 6))
    list(x = x, z = rbinom(n, 1, plogis(eta)), k = rpois(n, exp(eta)), y = eta + rnorm(n), o = cut(eta + rlogis(n), c(-Inf, -1, 0.5, Inf), labels = FALSE))
}

test_that("estimates agree with and without the Accelerate library", {
    skip_if(is.na(apple()), "the library is not available")
    d <- apple_data()
    fits <- c(lapply(c(0L, 1L, 2L, 3L), function(m) function() fastglm(d$x, d$z, family = binomial(), method = m)),
        function() fastglm(d$x, d$k, family = poisson(), method = 2L), function() fastglm(d$x, d$y, family = gaussian(), method = 2L),
        function() fastglm(d$x, d$z, family = binomial(), method = 2L, firth = TRUE))
    for (f in fits) {
        u <- with_apple(TRUE, f()); v <- with_apple(FALSE, f())
        expect_lt(max(abs(coef(u) - coef(v)) / v$se), 1e-6); expect_equal(u$se, v$se, tolerance = 1e-8); expect_equal(u$deviance, v$deviance, tolerance = 1e-10)
    }
})

test_that("results with the Accelerate library do not depend on the number of threads", {
    skip_if(is.na(apple()), "the library is not available"); skip_on_cran()
    d <- apple_data(n = 9001, p = 130, seed = 20270104)
    expect_thread_invariant(function(k) fastglm(d$x, d$z, family = binomial(), method = 2L, threads = k), c("coefficients", "se", "deviance"), rows = 700L)
})

test_that("forked processes and profiling work after a fit that used the Accelerate library", {
    skip_on_cran(); skip_on_os("windows")
    d <- apple_data(n = 4000, p = 120, seed = 20270105)
    f <- function(i) fastglm(d$x, d$z, family = binomial(), method = 2L)$deviance
    here <- f(1); job <- parallel::mcparallel(f(1)); r <- parallel::mccollect(job, wait = FALSE, timeout = 60)
    if (is.null(r)) tools::pskill(job$pid, tools::SIGKILL)
    suppressWarnings(parallel::mccollect(job, wait = TRUE)); expect_equal(r[[1L]], here, tolerance = 1e-10)
    out <- tempfile(); Rprof(out, interval = 0.002); p <- tryCatch(vapply(1:5, f, 0), finally = Rprof(NULL))
    expect_equal(p, rep(here, 5), tolerance = 1e-10)
})
