#' Fit a generalized linear model from a formula
#'
#' Constructs the model frame using the same conventions as [stats::glm()].
#' Factors, contrasts, offsets, missing observations, and prediction terms are
#' retained for subsequent inference and prediction.
#' @param x a model formula.
#' @param data,subset,na.action,weights,offset,contrasts See [stats::glm()].
#' @param family a GLM family.
#' @param method decomposition number or name; `"auto"` tries Cholesky and
#'   falls back to pivoted QR for a singular or ill-conditioned dense design.
#' @param tol,maxit convergence tolerance and iteration limit.
#' @param firth use mean bias reduction.
#' @param covariance where the information matrix behind the standard errors
#'   is evaluated. `"estimate"` (default) evaluates it at the reported
#'   coefficients, which takes one more pass over the data after convergence.
#'   `"previous"` uses the factorization from the final iteration, the
#'   convention of [stats::glm.fit()]; it saves that pass (roughly 10 percent
#'   of the fitting time for large data) and changes standard errors by a
#'   relative amount of order 1e-6 at the default tolerance. Coefficients agree
#'   to within the convergence tolerance. Bias-reduced fits (`firth = TRUE`)
#'   are not affected.
#' @param threads the number of threads for the compiled computations, or
#'   `NULL` (default) for the session setting of [fastglm_threads()]. Results
#'   are identical for every number of threads.
#' @param trace `TRUE` to print one line per iteration (the iteration,
#'   the passes over the data so far, the deviance, the step halvings of the
#'   iteration, and the elapsed seconds), `FALSE` for none, or `NULL`
#'   (default) for `getOption("fastglm.trace", FALSE)`. Lines are printed
#'   between iterations, so tracing off costs nothing.
#' @param ... additional arguments to [stats::glm()].
#' @returns A fitted model inheriting from `fastglmFit`, `glm`, and `lm`.
#' @export
fastglm.formula <- function(x, data, family = gaussian(), subset, na.action,
                            weights, offset, contrasts = NULL, method = 0L,
                            tol = 1e-8, maxit = 100L, firth = FALSE,
                            covariance = c("estimate", "previous"), threads = NULL,
                            trace = NULL, ...) {
    covariance <- match.arg(covariance)
    cl <- match.call(expand.dots = TRUE)
    cl[[1L]] <- quote(stats::glm)
    cl$formula <- cl$x
    cl$x <- TRUE
    cl$method <- quote(fastglm::fastglm_fit)
    cl$tol <- cl$maxit <- cl$firth <- cl$covariance <- cl$threads <- cl$trace <- NULL
    cl$control <- list(fastmethod = method, tol = tol, maxit = maxit, firth = firth, covariance = covariance,
                       threads = threads, trace = trace)
    backend <- getOption("fastglm.backend", "native")
    if (identical(backend, "native")) {
        out <- eval(cl, parent.frame())
    } else if (identical(backend, "xtx")) {
        out <- .xtx_fit(cl, parent.frame(), x, family, contrasts, ...)
    } else stop("fastglm.backend must be 'native' or 'xtx'.")
    # Functions for glm objects, such as MASS::dropterm() and car::Anova(),
    # refit with glm.fit(control = object$control), which accepts only the
    # fields of glm.control(). Bias-reduced fits keep their own controls, so
    # that such a refit, which would maximize the likelihood, stops.
    if (!isTRUE(firth) && is.list(out$control)) {
        out$fastglm.control <- out$control
        out$control <- stats::glm.control(epsilon = tol, maxit = maxit)
    }
    out$call <- match.call()
    out$call[[1L]] <- quote(fastglm::fastglm)
    # Rename x to formula in place, so the call keeps the user's argument order.
    names(out$call)[names(out$call) == "x"] <- "formula"
    out
}

.prediction_design <- function(object, newdata = NULL, offset = NULL, structured = FALSE) {
    if (is.null(newdata)) {
        x <- object$x
        if (is.null(x) && !is.null(object$terms)) x <- model.matrix(object)
        off <- object$offset
    } else if (!is.null(object$terms)) {
        tt <- delete.response(object$terms)
        if (structured && !length(attr(tt, "offset"))) {
            x <- XtX::design_matrix(object$x, newdata, na.action = na.pass)
            off <- NULL
        } else {
            mf <- model.frame(tt, newdata, na.action = na.pass, xlev = object$xlevels)
            x <- if (structured) XtX::design_matrix(tt, mf, contrasts.arg = object$contrasts) else
                model.matrix(tt, mf, contrasts.arg = object$contrasts)
            off <- model.offset(mf)
        }
        if (is.null(offset) && !is.null(object$call$offset)) {
            ext <- eval(object$call$offset, newdata, environment(object$terms))
            off <- if (is.null(off)) ext else off + ext
        }
        source.offset <- object$source$schema$offset
        if(is.null(offset) && length(source.offset)) {
            name <- source.offset[[1L]]
            if(!name %in% names(newdata)) stop("prediction data lack offset column '",name,"'",call.=FALSE)
            off <- if(is.null(off)) newdata[[name]] else off+newdata[[name]]
        }
    } else {
        x <- newdata
        if (is.null(dim(x))) x <- as.matrix(x)
        off <- NULL
    }
    if (is.null(x)) stop("prediction requires newdata or a retained design", call. = FALSE)
    if (ncol(x) != length(coef(object))) stop("prediction design has the wrong number of columns", call. = FALSE)
    if (!is.null(offset)) off <- offset
    if (is.null(off)) off <- rep(0, nrow(x))
    if (length(off) == 1L) off <- rep(off, nrow(x))
    if (length(off) != nrow(x)) stop("prediction offset has the wrong length", call. = FALSE)
    list(x = x, offset = off)
}

# Perform row calculations in blocks, including for sparse and mapped designs.
.design_blocks <- function(x, fun, block.size = 8192L) {
    n <- nrow(x)
    for (first in seq.int(1L, max(1L, n), by = block.size)) {
        if (n == 0L) break
        index <- first:min(n, first + block.size - 1L)
        z <- if (inherits(x, "big.matrix")) x[index, , drop = FALSE] else x[index, , drop = FALSE]
        fun(as.matrix(z), index)
    }
    invisible(NULL)
}

.quad_rows <- function(x, covariance) {
    # Rows with missing values go through the blocks below.
    if (inherits(x, "xtx_matrix") && XtX::design_finite(x))
        return(XtX::design_products(x, V = covariance, outputs = "diag_xvxt")$diag_xvxt)
    out <- numeric(nrow(x))
    .design_blocks(x, function(z, i) out[i] <<- rowSums((z %*% covariance) * z))
    out
}

.has_stream_qr <- function(object) {
    inherits(object, "fastglm_stream") && !is.null(object$qr)
}

.model_eta <- function(x, object, offset) {
    b <- coef(object)
    if (!.has_stream_qr(object)) {
        # A sparse (Matrix) design gives an S4 product, which drop() keeps.
        eta <- x %*% b[!is.na(b)]
        eta <- if (inherits(eta, "Matrix")) stats::setNames(as.vector(eta), rownames(x)) else drop(eta)
        return(eta + offset)
    }
    out <- numeric(nrow(x))
    .design_blocks(x, function(z, i) out[i] <<- streaming_qr_eta(z, b, offset[i]))
    names(out) <- rownames(x)
    out
}

# The retained factor obeys (sqrt(W) * X / scale)[, pivot] = Q R.
# Transform rows before taking products to avoid cancellation in x V x'.
.stream_qr_transform <- function(x, qr) {
    z <- sweep(as.matrix(x)[, qr$pivot, drop = FALSE], 2L,
               qr$scale[qr$pivot], "/")
    t(forwardsolve(t(qr$R), t(z)))
}

.model_quad_rows <- function(x, object) {
    if (.has_stream_qr(object)) {
        out <- numeric(nrow(x))
        .design_blocks(x, function(z, i) {
            transformed <- .stream_qr_transform(z, object$qr)
            out[i] <<- rowSums(transformed^2)
        })
        return(out)
    }
    good <- !is.na(coef(object))
    .quad_rows(x, object$cov.unscaled[good, good, drop = FALSE])
}

#' @export
predict.fastglmFit <- function(object, newdata = NULL,
                               type = c("link", "response", "terms"),
                               se.fit = FALSE, dispersion = NULL, offset = NULL,
                               terms = NULL, ...) {
    scope <- .fastglm_scope_fit_threads(object)
    on.exit(scope$restore(), add = TRUE)
    predict.fastglm(object, newdata, type, se.fit, dispersion, offset, terms, ...)
}

#' @export
model.matrix.fastglm <- function(object, ...) {
    # A big.matrix design does not survive saveRDS(); checking here makes
    # every method that needs the design stop clearly instead of crashing R.
    if (!is.null(object$x)) {
        .check_big_alive(object$x)
        return(object$x)
    }
    if (is.null(object$terms)) stop("model matrix was not retained", call. = FALSE)
    stats::model.matrix(object$terms, model.frame(object), contrasts.arg = object$contrasts)
}

#' @export
model.matrix.fastglmFit <- model.matrix.fastglm

#' @export
nobs.fastglm <- function(object, ...) {
    if (!is.null(object$nobs)) object$nobs else sum(object$prior.weights > 0)
}

#' @export
nobs.fastglmFit <- nobs.fastglm

#' @export
hatvalues.fastglm <- function(model, ...) {
    good <- !is.na(coef(model))
    x <- model.matrix(model)
    if (!all(good)) x <- x[, good, drop = FALSE]
    h <- model$weights * .quad_rows(x, model$cov.unscaled[good, good, drop = FALSE])
    if (!is.null(model$na.action)) {
        h <- napredict(model$na.action, h)
        h[as.integer(model$na.action)] <- 0
    }
    h
}

#' @export
hatvalues.fastglmFit <- hatvalues.fastglm

#' Confidence intervals for GLM coefficients
#'
#' Returns Wald intervals by default. With `method = "profile"`,
#' maximum-likelihood fits use profile likelihood intervals: each endpoint is
#' the root of the signed square root of the scaled deviance difference, the
#' statistic of [stats::confint()] for `glm` fits, found by root finding
#' rather than interpolation. An endpoint is infinite when the profile does not
#' reach the cutoff (for example under separation). Binomial-logit Firth fits
#' use penalized profile likelihood intervals; see [fastglm_profile_test()]
#' for assumptions, numerical controls, and diagnostics.
#' @param object a fitted fastglm model.
#' @param parm coefficient names or indices; defaults to all coefficients.
#' @param level confidence level.
#' @param ... additional arguments reserved for methods.
#' @param method `"wald"` or `"profile"`.
#' @param control numerical controls for profile inference.
#' @param vcov. optional covariance matrix of the coefficients for Wald
#'   intervals, for example from [fastglm_vcov()], or a function that computes
#'   it from the fit.
#' @returns A matrix with lower and upper confidence limits. Profile intervals
#'   additionally carry convergence and endpoint diagnostics as attributes.
#' @export
confint.fastglm <- function(object, parm, level = 0.95, ...,
                            method = c("wald", "profile"), control = list(),
                            vcov. = NULL) {
    scope <- .fastglm_scope_fit_threads(object)
    on.exit(scope$restore(), add = TRUE)
    # Internal refits are not traced, even under options(fastglm.trace = TRUE).
    no.trace <- .fastglm_scope_trace(FALSE)
    on.exit(no.trace$restore(), add = TRUE)
    b <- coef(object)
    if (missing(parm)) parm <- seq_along(b)
    method <- match.arg(method)
    if (method == "profile") {
        if (!is.null(vcov.)) stop("'vcov.' is only used for Wald intervals", call. = FALSE)
        return(.fastglm_profile_confint(object, parm, level, control))
    }
    q <- if (is.na(.fixed_dispersion(object$family))) qt((1 + level) / 2, object$df.residual) else qnorm((1 + level) / 2)
    .wald_confint(b, sqrt(diag(if (is.null(vcov.)) vcov(object) else .supplied_vcov(object, vcov.))),
                  parm, level, q)
}

#' @export
confint.fastglmFit <- confint.fastglm

#' @export
simulate.fastglm <- function(object, nsim = 1L, seed = NULL, ...) {
    if (!is.null(seed)) {
        had <- exists(".Random.seed", .GlobalEnv, inherits = FALSE)
        if (had) old <- get(".Random.seed", .GlobalEnv)
        on.exit(if (had) assign(".Random.seed", old, .GlobalEnv) else
            if (exists(".Random.seed", .GlobalEnv, inherits = FALSE)) rm(".Random.seed", envir = .GlobalEnv))
        set.seed(seed)
    }
    if (is.null(object$fitted.values)) stop("simulation requires retained fitted values", call. = FALSE)
    fam <- object$family$family; mu <- object$fitted.values; n <- length(mu)
    w <- object$prior.weights
    draw <- function() {
        if (fam == "poisson") rpois(n, mu)
        else if (fam == "binomial") {
            size <- object$n
            if (length(size) != n) size <- rep(size, n)
            if(all(size==1)) {
                size <- w
                if(any(size>0 & abs(size-round(size))>1e-7))
                    stop("binomial simulation requires integer trial weights",call.=FALSE)
            }
            size[size==0] <- 1
            rbinom(n, size, mu) / size
        } else if (startsWith(fam, "Negative Binomial")) rnbinom(n, mu = mu, size = family_params(object$family)["theta"])
        else if (fam == "gaussian") rnorm(n, mu, sqrt(object$dispersion / w))
        else if (fam == "Gamma") rgamma(n, shape = w / object$dispersion, scale = mu * object$dispersion / w)
        else stop("simulation is unavailable for this family", call. = FALSE)
    }
    out <- as.data.frame(replicate(nsim, draw()))
    names(out) <- paste0("sim_", seq_len(nsim))
    out
}

#' @export
simulate.fastglmFit <- simulate.fastglm

#' @export
weights.fastglm <- function(object,type=c("prior","working"),...) {
    type <- match.arg(type)
    if(type=="prior") object$prior.weights else object$weights
}
