.xtx_require <- function() {
    if (!requireNamespace("XtX", quietly = TRUE) || numeric_version(getNamespaceVersion("XtX")) < "0.0.1.7")
        stop("Install XtX >= 0.0.1.7 to use the XtX backend.")
}

# Gaussian fits request one pair of products. Other families use the
# same plan for tile evaluation or, where unavailable, weighted products.
.xtx_ops <- function(x, family_code, start_consistent) {
    .xtx_require()
    if (!family_code %in% c(0L, 3L, 7L))
        stop("XtX supports gaussian(identity), binomial(logit) and poisson(log) only.")
    plan <- XtX::design_prepare(x)
    list(
        plan = plan,
        start_consistent = start_consistent,
        times = function(beta) as.vector(x %*% beta),
        moments = function(z, w) {
            outputs <- if (is.null(w)) c("xtx", "xty") else c("xtwx", "xtwy")
            XtX::design_products(plan, y = z, w = w, outputs = outputs)
        }
    )
}

.xtx_fit <- function(cl, env, formula, family, contrasts, ...) {
    allowed <- c("start", "etastart", "mustart", "singular.ok")
    if (...length() && (is.null(...names()) || !all(...names() %in% allowed)))
        stop("Unsupported additional argument for the XtX backend.")
    .xtx_require()
    cl$formula <- quote(.xtx_formula)
    if (!is.null(cl$etastart) || !is.null(cl$mustart)) {
        # glm includes row-specific starts in subsetting and NA removal.
        cl$method <- "model.frame"
        mf <- eval(cl, list(.xtx_formula = formula), env)
        tt <- terms(mf)
        a <- list(x = XtX::design_matrix(tt, mf, contrasts.arg = contrasts), terms = tt,
                  y = model.response(mf), weights = model.weights(mf), offset = model.offset(mf),
                  etastart = model.extract(mf, "etastart"), mustart = model.extract(mf, "mustart"),
                  xlevels = stats::.getXlevels(tt, mf), na.action = attr(mf, "na.action"))
    } else {
        # Forward unevaluated subset, weight and offset expressions just as glm does.
        fields <- c("formula", "data", "subset", "weights", "na.action", "offset")
        mc <- cl[c(1L, match(fields, names(cl), 0L))]
        mc[[1L]] <- quote(XtX::design_matrices)
        mc$contrasts.arg <- contrasts
        a <- eval(mc, list(.xtx_formula = formula), env)
        # model.response supplies row names for grouped binomial counts
        # and drops the dimension of a one-column response.
        if (is.matrix(a$y))
            a$y <- model.response(structure(list(a$y), terms = a$terms, row.names = rownames(a$x)))
    }
    x <- a$x
    attr(x, "assign") <- x$setup$assign
    fit <- fastglm_fit(x, a$y, family = family, control = cl$control,
                       weights = a$weights, offset = a$offset, start = eval(cl$start, env),
                       etastart = a$etastart, mustart = a$mustart,
                       intercept = attr(a$terms, "intercept") == 1L)
    structure(c(fit, list(terms = a$terms, formula = formula, control = cl$control,
                          method = fastglm_fit, na.action = a$na.action,
                          contrasts = x$contrasts, xlevels = a$xlevels,
                          backend = "xtx")), class = c(fit$class, "glm", "lm"))
}

.xtx_prediction <- function(x, b, V) {
    # Keep na.pass rows even when the combined product needs finite rows.
    tryCatch(XtX::design_products(x, b, V = V, outputs = c("xb", "diag_xvxt")),
             error = function(e) {
                 if (nrow(x) && XtX::design_finite(x)) stop(e)
                 NULL
             })
}
