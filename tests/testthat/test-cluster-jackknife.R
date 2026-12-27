# HC3 with clusters: compared with fits that leave out each cluster.
one_step <- function(X, y, w, off, family, b, id) {
    changes <- vapply(unique(id[w > 0]), function(g) {
        k <- id != g & w > 0; eta <- drop(X[k, ] %*% b) + off[k]; mu <- family$linkinv(eta)
        dm <- family$mu.eta(eta); omega <- w[k] * dm^2 / family$variance(mu)
        coef(lm.wfit(X[k, ], (y[k] - mu) / dm, omega))
    }, numeric(ncol(X)))
    unname(tcrossprod(changes))
}
test_that("HC3 with clusters equals the leave-one-cluster-out calculation", {
    set.seed(83); n <- 300
    X <- cbind(a = 1, x = rnorm(n), z = rbinom(n, 1, 0.4)); w <- rep(1:2, length.out = n)
    w[c(5, 17)] <- 0; off <- runif(n, -0.2, 0.2); eta <- drop(X %*% c(-0.2, 0.4, 0.3)) + off
    ids <- list(large = rep(1:12, each = 25), uneven = sample(c(1:5, rep(6:30, 3)), n, TRUE),
                small = rep(letters[1:26], length.out = n)[rank(runif(n))], pairs = rep(1:150, 2),
                single = seq_len(n))
    y <- list(gaussian = eta + rnorm(n), poisson = rpois(n, exp(eta)),
              cloglog = rbinom(n, 1, plogis(eta)), Gamma = rgamma(n, 2, scale = exp(eta) / 2))
    families <- list(gaussian = gaussian(), poisson = poisson(),
                     cloglog = binomial("cloglog"), Gamma = Gamma("log"))
    for (nm in names(families)) {
        f <- fastglm(X, y[[nm]], family = families[[nm]], weights = w, offset = off, tol = 1e-13)
        for (id in ids) {
            V <- fastglm_vcov(f, type = "HC3", cluster = id)
            expect_equal(unname(V), one_step(X, y[[nm]], w, off, families[[nm]], coef(f), id),
                         tolerance = 1e-7, info = nm)
            expect_equal(fastglm_vcov(f, type = "HC3", cluster = id, block.size = 7L), V, tolerance = 1e-10)
            G <- length(unique(id[w > 0]))
            expect_equal(fastglm_vcov(f, type = "HC3", cluster = id, cadjust = FALSE), V * (G - 1) / G)
        }
        expect_equal(fastglm_vcov(f, type = "HC3", cluster = seq_len(n)), fastglm_vcov(f, type = "HC3"),
                     tolerance = 1e-8)
    }
    # Sparse design, and refits of a linear model.
    f <- fastglm(X, y$poisson, family = poisson(), tol = 1e-12)
    s <- fastglm(methods::as(X, "CsparseMatrix"), y$poisson, family = poisson(), tol = 1e-12)
    expect_equal(unname(fastglm_vcov(s, type = "HC3", cluster = ids$small)),
                 unname(fastglm_vcov(f, type = "HC3", cluster = ids$small)), tolerance = 1e-7)
    g <- fastglm(X, y$gaussian)
    refits <- vapply(1:12, function(k) coef(lm.fit(X[ids$large != k, ], y$gaussian[ids$large != k])), numeric(3))
    expect_equal(unname(fastglm_vcov(g, type = "HC3", cluster = ids$large)),
                 unname(tcrossprod(refits - coef(g))), tolerance = 1e-8)
})
test_that("HC3 with clusters agrees with sandwich for linear models", {
    skip_if_not_installed("sandwich")
    set.seed(84); d <- data.frame(x = rnorm(120), id = rep(1:15, 8)); d$y <- d$x + rnorm(15)[d$id] + rnorm(120)
    for (cadjust in c(TRUE, FALSE))
        expect_equal(fastglm_vcov(fastglm(y ~ x, data = d), type = "HC3", cluster = d$id, cadjust = cadjust),
                     sandwich::vcovCL(lm(y ~ x, data = d), cluster = d$id, type = "HC3", cadjust = cadjust),
                     tolerance = 1e-8, ignore_attr = TRUE)
})
test_that("HC3 with clusters handles aliased coefficients and reports unusable clusters", {
    set.seed(85); d <- data.frame(x = rnorm(200), id = rep(1:20, 10)); d$y <- rpois(200, 1); d$x2 <- 2 * d$x
    f <- fastglm(y ~ x + x2, data = d, family = poisson()); h <- fastglm(y ~ x, data = d, family = poisson())
    V <- fastglm_vcov(f, type = "HC3", cluster = d$id)
    expect_equal(sum(is.na(diag(V))), 1L)
    expect_equal(V[1, 1], fastglm_vcov(h, type = "HC3", cluster = d$id)[1, 1], tolerance = 1e-7)
    d$only <- as.numeric(d$id == 7)
    u <- fastglm(y ~ x + only, data = d, family = poisson())
    expect_error(fastglm_vcov(u, type = "HC3", cluster = d$id), "without cluster '7'")
    expect_error(fastglm_vcov(h, type = "HC3", cluster = c(NA, d$id[-1])), "invalid cluster")
    expect_error(fastglm_vcov(h, type = "HC3", cluster = rep(1, 200)), "at least two")
})
