test_that("XtX uses the same GLM solver on factor interactions", {
    skip_if_not_installed("XtX", "0.0.1.7")
    old <- options("fastglm.backend")
    on.exit(options(old))
    set.seed(42)
    d <- data.frame(x = rnorm(2000), g = gl(10, 200), w = sample(1:3, 2000, TRUE))
    for (fam in list(binomial(), poisson(), gaussian())) {
        d$y <- switch(fam$family,
                      binomial = rbinom(2000, 1, plogis(d$x)),
                      poisson = rpois(2000, exp(.2*d$x)),
                      gaussian = d$x + rnorm(2000))
        for (cov in c("estimate", "previous")) {
            run <- function(key) {
                options(fastglm.backend = key)
                fastglm(y ~ x*g, data = d, family = fam, weights = w, method = "llt", covariance = cov)
            }
            a <- run("native")
            b <- run("xtx")
            expect_s3_class(b$x, "xtx_matrix")
            expect_equal(coef(b), coef(a))
            expect_equal(vcov(b), vcov(a))
            expect_equal(b$iter, a$iter)
            expect_equal(b$deviance, a$deviance)
            expect_equal(b$weights, a$weights)
            expect_equal(b$fitted.values, a$fitted.values)
            expect_equal(b$residuals, a$residuals)
            expect_equal(hatvalues(b), hatvalues(a))
            expect_equal(predict(b, d[1:7, ]), predict(a, d[1:7, ]))
            expect_equal(predict(b, se.fit = TRUE), predict(a, se.fit = TRUE))
            expect_equal(predict(b, d[1:7, ], type = "response", se.fit = TRUE),
                         predict(a, d[1:7, ], type = "response", se.fit = TRUE))
        }
    }
    expect_error(fastglm(y ~ x, data = d, family = poisson()), "llt")
    expect_error(fastglm(y ~ x, data = transform(d, y = abs(y) + 1),
                         family = gaussian("log"), method = "llt"), "identity")
})

test_that("XtX and native fits use the same formula rows and offsets", {
    skip_if_not_installed("XtX", "0.0.1.7")
    old <- options("fastglm.backend")
    on.exit(options(old))
    d <- mtcars
    d$wt[1] <- NA
    b <- c(0, 0)
    run <- function(key) {
        options(fastglm.backend = key)
        fastglm(carb ~ wt, data = d, family = poisson(), subset = cyl != 6,
                offset = log(hp), na.action = na.omit, method = "ldlt", start = b)
    }
    native <- run("native")
    xtx <- run("xtx")
    expect_null(xtx[["model"]])
    expect_null(xtx[["data"]])
    expect_equal(predict(xtx, d, se.fit = TRUE), predict(native, d, se.fit = TRUE))
    expect_equal(rownames(xtx$x), rownames(native$model))
    expect_equal(rownames(model.frame(xtx)), rownames(native$model))
    expect_equal(coef(xtx), coef(native))
    expect_equal(vcov(xtx), vcov(native))
    expect_equal(xtx$null.deviance, native$null.deviance)
})

test_that("XtX keeps grouped binomial starts aligned with the formula rows", {
    skip_if_not_installed("XtX", "0.0.1.7")
    old <- options("fastglm.backend")
    on.exit(options(old))
    d <- transform(mtcars, w = as.numeric(hp > 70), initial = rep(0.1, nrow(mtcars)))
    d$initial[2] <- NA
    run <- function(key, initialized) {
        options(fastglm.backend = key)
        if (!initialized)
            return(fastglm(cbind(carb, 10 - carb) ~ wt + offset(hp/1000), data = d,
                           family = binomial(), weights = w, method = "llt"))
        fastglm(cbind(carb, 10 - carb) ~ wt + offset(hp/1000), data = d,
                family = binomial(), subset = gear > 3, weights = w, etastart = initial,
                na.action = na.omit, method = "llt")
    }
    for (initialized in c(FALSE, TRUE)) {
        a <- run("native", initialized)
        b <- run("xtx", initialized)
        expect_equal(coef(b), coef(a))
        expect_equal(b$prior.weights, a$prior.weights)
        expect_equal(b$weights, a$weights)
        expect_equal(b$deviance, a$deviance)
        expect_equal(predict(b, d, se.fit = TRUE), predict(a, d, se.fit = TRUE))
    }
})

test_that("XtX handles step halving, iteration limits and higher-order terms", {
    skip_if_not_installed("XtX", "0.0.1.7")
    old <- options("fastglm.backend")
    on.exit(options(old))
    set.seed(123)
    d <- data.frame(g = gl(3, 100), x = rnorm(300), z = rnorm(300), y = rpois(300, 2))
    run <- function(key, ..., family = poisson()) {
        options(fastglm.backend = key)
        suppressWarnings(fastglm(..., data = d, method = "llt", family = family))
    }
    compare <- function(...) {
        a <- run("native", ...)
        b <- run("xtx", ...)
        expect_equal(b$converged, a$converged)
        expect_equal(b$iter, a$iter)
        expect_equal(coef(b), coef(a))
        expect_equal(vcov(b), vcov(a))
        expect_equal(b$linear.predictors, a$linear.predictors)
        expect_equal(b$deviance, a$deviance)
    }
    compare(y ~ x, start = c(-2, 0))
    compare(y ~ x, maxit = 1L)
    compare(y ~ x, maxit = 1L, family = gaussian())
    compare(y ~ x * z * g, contrasts = list(g = "contr.sum"))
})

test_that("XtX returns a full Gaussian fit with and without prior weights", {
    skip_if_not_installed("XtX", "0.0.1.7")
    old <- options("fastglm.backend")
    on.exit(options(old))
    d <- transform(mtcars, g = factor(cyl), w = as.numeric(gear != 5) * wt)
    d$hp[3] <- NA
    for (weighted in c(FALSE, TRUE)) {
        run <- function(key) {
            options(fastglm.backend = key)
            if (weighted)
                fastglm(mpg ~ hp + wt + offset(drat), data = d, weights = w,
                        na.action = na.exclude, method = "ldlt", start = c(1, 2, 3))
            else fastglm(mpg ~ wt * g, data = d, method = "llt")
        }
        ref <- if (weighted) lm(mpg ~ hp + wt + offset(drat), data = d, weights = w,
                                na.action = na.exclude) else lm(mpg ~ wt * g, data = d)
        a <- run("native")
        b <- run("xtx")
        expect_true(b$converged)
        expect_s3_class(b, "fastglmFit")
        expect_s3_class(b$x, "xtx_matrix")
        expect_equal(coef(b), coef(ref))
        expect_equal(vcov(b), vcov(ref))
        expect_equal(deviance(b), deviance(ref))
        expect_equal(df.residual(b), df.residual(ref))
        expect_equal(b$iter, a$iter)
        expect_equal(b$dispersion, a$dispersion)
        expect_equal(b$null.deviance, a$null.deviance)
        expect_equal(fitted(b), fitted(a))
        expect_equal(residuals(b), residuals(a))
        expect_equal(logLik(b), logLik(a))
        expect_equal(summary(b)$coefficients, summary(a)$coefficients)
        expect_equal(predict(b, d, se.fit = TRUE), predict(a, d, se.fit = TRUE))
    }
})
