# summary() and confint() use a covariance supplied as 'vcov.' in every model
# class; it was once ignored without a message.
test_that("summary() and confint() use a supplied covariance", {
    set.seed(77); n <- 400
    d <- data.frame(x = rnorm(n), id = rep(1:80, 5))
    d$y <- rnbinom(n, mu = exp(0.3 + 0.3 * d$x), size = 1)
    d$b <- rbinom(n, 1, plogis(d$x)); d$g <- d$b * rgamma(n, 2, 1)
    d$o <- ordered(cut(d$x + rlogis(n), 3, labels = FALSE)); d$m <- factor(sample(3, n, TRUE))
    X <- cbind(int = 1, x = d$x)
    source <- function(i) if (i <= 2) {
        j <- ((i - 1) * 200 + 1):(i * 200); list(X = X[j, ], y = d$b[j])
    }
    fits <- list(formula = fastglm(b ~ x, data = d, family = binomial()),
        matrix = fastglm(X, d$b, family = binomial()),
        glm = glm(b ~ x, data = d, family = binomial(), method = fastglm_fit),
        gaussian = fastglm(y ~ x, data = d),
        firth = fastglm(b ~ x, data = d, family = binomial(), firth = TRUE),
        stream = fastglm_streaming(source, 2, family = binomial()),
        nb = fastglm_nb(y ~ x, data = d),
        truncated = fastglm_truncated(X[d$y > 0, ], d$y[d$y > 0]),
        hurdle = fastglm_hurdle(y ~ x, data = d), zi = fastglm_zi(y ~ x | 1, data = d),
        twopart = fastglm_twopart(g ~ x, data = d),
        ordinal = fastglm_ordinal(o ~ x, data = d),
        partial = fastglm_ordinal(o ~ x, data = d, nonparallel = ~ x),
        multinomial = fastglm_multinom(m ~ x, data = d))
    se <- function(s) {
        z <- s$coefficients
        if (is.null(z)) z <- rbind(s$thresholds[, 1:2], s$location[, 1:2])
        z[, "Std. Error"]
    }
    for (name in names(fits)) {
        fit <- fits[[name]]; V <- 4 * as.matrix(vcov(fit)); b <- coef(fit)
        plain <- confint(fit); wide <- confint(fit, vcov. = V)
        expect_equal(unname(wide[, 2] - wide[, 1]), 2 * unname(plain[, 2] - plain[, 1]),
                     tolerance = 1e-8, info = name)
        expect_equal(unname(rowMeans(wide)), unname(b), tolerance = 1e-8, info = name)
        expect_equal(confint(fit, vcov. = function(object) 4 * as.matrix(vcov(object))), wide,
                     info = name)
        expect_equal(unname(se(summary(fit, vcov. = V))), 2 * unname(se(summary(fit))),
                     tolerance = 1e-8, info = name)
        expect_match(paste(capture.output(print(summary(fit, vcov. = V))), collapse = "\n"),
                     "supplied covariance", info = name)
        expect_error(summary(fit, vcov. = V[1, 1, drop = FALSE]), "covariance|vcov", info = name)
        expect_error(confint(fit, vcov. = diag(c(-1, rep(1, length(b) - 1)))), "nonnegative", info = name)
    }
    expect_error(confint(fits$formula, method = "profile", vcov. = vcov(fits$formula)), "Wald")
    expect_error(confint(fits$ordinal, method = "profile", vcov. = vcov(fits$ordinal)), "Wald")
    # A clustered covariance, and a joint covariance that includes theta.
    V <- fastglm_vcov(fits$formula, type = "HC1", cluster = d$id)
    expect_equal(unname(summary(fits$formula, vcov. = V)$coefficients[, 2]), unname(sqrt(diag(V))))
    J <- vcov(fits$nb, full = TRUE)
    expect_equal(unname(summary(fits$nb, vcov. = J)$coefficients[, 2]), unname(sqrt(diag(J))[1:2]))
})

test_that("a score test of an unsupported model points to the Wald test", {
    set.seed(79); d <- data.frame(x = rnorm(200)); d$y <- rnbinom(200, mu = exp(0.2 * d$x), size = 1)
    expect_error(fastglm_score_test(fastglm_nb(y ~ x, data = d), terms = "x"), "fastglm_wald_test")
})

test_that("the default type of a clustered covariance is HC1 for GLMs", {
    set.seed(80); d <- data.frame(x = rnorm(200), id = rep(1:40, 5)); d$y <- rpois(200, exp(0.2 * d$x))
    f <- fastglm(y ~ x, data = d, family = poisson())
    expect_equal(fastglm_vcov(f, cluster = d$id), fastglm_vcov(f, type = "HC1", cluster = d$id))
    expect_equal(fastglm_vcov(f), fastglm_vcov(f, type = "HC3"))
    expect_error(fastglm_vcov(f, type = "HC2", cluster = d$id), "HC0, HC1, and HC3")
})
