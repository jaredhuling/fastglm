# Functions of other packages that refit or summarize glm objects.
quine_fits <- function() {
    q <- MASS::quine
    list(q = q, f = fastglm(Days ~ Eth + Sex + Age + Lrn, data = q, family = poisson(), tol = 1e-11),
         g = glm(Days ~ Eth + Sex + Age + Lrn, data = q, family = poisson(), epsilon = 1e-11))
}
test_that("MASS selection functions and car::Anova() agree with glm()", {
    skip_if_not_installed("MASS")
    z <- quine_fits()
    expect_equal(as.data.frame(MASS::dropterm(z$f, test = "Chisq")),
                 as.data.frame(MASS::dropterm(z$g, test = "Chisq")), tolerance = 1e-7)
    expect_equal(coef(MASS::stepAIC(z$f, trace = 0)), coef(MASS::stepAIC(z$g, trace = 0)), tolerance = 1e-6)
    expect_equal(names(z$f$control), names(glm.control()))
    # The refits of anova() keep the solver and tolerance of the fit.
    expect_equal(anova(z$f, test = "Chisq")$Deviance, anova(z$g, test = "Chisq")$Deviance, tolerance = 1e-7)
    # A bias-reduced fit is not refitted by maximum likelihood.
    b <- fastglm(as.numeric(Days > 10) ~ Eth + Sex, data = z$q, family = binomial(), firth = TRUE)
    expect_error(MASS::dropterm(b))
})
test_that("glm(method = fastglm_fit) uses the tolerance of glm.control()", {
    x <- seq(-2, 2, length.out = 50); y <- rep(c(0, 1, 0, 1, 1), 10)
    fit <- function(e) glm(y ~ x, family = binomial("cauchit"), method = fastglm_fit, control = glm.control(epsilon = e))
    expect_lt(fit(1e-1)$iter, fit(1e-12)$iter)
    expect_equal(fastglm_control(epsilon = 1e-3)$tol, 1e-3)
    expect_equal(fastglm_control(epsilon = 1e-3, tol = 1e-5)$tol, 1e-5)
})
test_that("vcov() of ordinal fits accepts 'complete' and no other extra argument", {
    skip_if_not_installed("MASS")
    for (np in list(NULL, ~ Infl)) {
        o <- fastglm_ordinal(Sat ~ Infl + Type, data = MASS::housing, weights = Freq, nonparallel = np)
        expect_equal(vcov(o, complete = FALSE), vcov(o))
        expect_error(vcov(o, compleet = FALSE), "unused")
        expect_error(vcov(o, "all", "model", NULL, TRUE, 100L, 3), "unused")
    }
})
test_that("fastglm_diagnostics() flags an estimate on the boundary of the valid region", {
    # y = (0, 1, 5) at x = (0, 1, 2): the maximum has mean 0 at x = 0 and slope 6 / 3.
    d <- data.frame(x = 0:2, y = c(0, 1, 5))
    expect_warning(f <- fastglm(y ~ x, data = d, family = poisson("identity")), "boundary")
    expect_equal(unname(coef(f)), c(0, 2), tolerance = 1e-6)
    expect_true(fastglm_diagnostics(f)$boundary)
    expect_output(print(fastglm_diagnostics(f)), "Boundary flag: +yes")
    g <- fastglm(y ~ x, data = d, family = gaussian())
    expect_false(fastglm_diagnostics(g)$boundary)
})
