test_that("influence statistics of formula fits agree with those of glm()", {
    skip_if_not_installed("MASS")
    b <- MASS::birthwt
    b$race <- factor(b$race); b$age2 <- 2 * b$age
    b$w <- replace(rep(1:3, 63), c(3, 9), 0); b$lwt[4] <- NA
    compare <- function(formula, family, ...) {
        environment(formula) <- environment()
        f <- fastglm(formula, data = b, family = family, tol = 1e-12, ...)
        g <- glm(formula, data = b, family = family, control = list(epsilon = 1e-12), ...)
        for (h in list(influence, rstandard, rstudent, cooks.distance, dfbeta, dfbetas))
            expect_equal(h(f), h(g), tolerance = 1e-4)
        f
    }
    fit <- compare(low ~ age + lwt + race, binomial())
    # With a redundant predictor, the fit and glm() can omit different columns.
    f <- fastglm(ftv ~ age + age2 + race, data = b, family = poisson(), tol = 1e-12)
    kept <- if (is.na(coef(f)[["age"]])) ftv ~ age2 + race else ftv ~ age + race
    g <- glm(kept, data = b, family = poisson(), control = list(epsilon = 1e-12))
    expect_equal(cooks.distance(f), cooks.distance(g), tolerance = 1e-4)
    expect_equal(unname(influence(f)$coefficients), unname(influence(g)$coefficients), tolerance = 1e-4)
    compare(ftv ~ age + race, quasipoisson(), weights = b$w)
    compare(bwt ~ age + lwt, Gamma("log"), na.action = na.exclude)
    grDevices::pdf(NULL); on.exit(grDevices::dev.off())
    expect_no_error(plot(fit, which = 1:6))
    firth <- fastglm(low ~ age, data = b, family = binomial(), firth = TRUE)
    expect_error(influence(firth), "bias-reduced")
})
