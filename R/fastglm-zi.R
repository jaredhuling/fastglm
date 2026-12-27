#' Zero-inflated Poisson / Negative-Binomial regression
#'
#' Fits a zero-inflated count model: a binary inflation component combined
#' with a Poisson or NB count component, where the count component is the
#' *original* (non-truncated) distribution.  Excess zeros above what the
#' count model implies are absorbed by the inflation component.
#'
#' Estimation uses an EM algorithm with all numerical loops in C++.  The
#' E-step computes the posterior `tau_i = P(Z_i = 1 | y_i)` analytically;
#' M-steps fit the inflation logit/probit/cloglog/log and the Poisson/NB
#' count regression via the existing native fastglm IRLS (with
#' weights `w_i (1 - tau_i)` on the count side).  For NB, an inner Brent
#' MLE re-estimates `theta` after the count-side beta step.  Final vcov
#' comes from the numerical Jacobian of the analytical observed score at
#' the EM fixed point (block-structured for `(gamma, beta, theta)`).
#'
#' This is the fastglm analogue of [pscl::zeroinfl()] -- coefficients
#' agree to 1e-5 on standard datasets (slightly looser than hurdle to
#' allow for the EM iteration), with all numerical loops in C++.
#'
#' @param formula a [Formula::Formula] of the form `y ~ x1 + x2 | z1 + z2`
#'   where the right-hand side after `|` specifies the inflation design.
#'   If `|` is absent, the same RHS is used for both parts. A list with
#'   elements `count` and `zero` (formulas, as [stats::step()] writes the
#'   terms of the model into its call) is taken as the formula
#'   `y ~ count terms | zero terms`. Alternatively, a
#'   numeric count-design matrix, with `response` and optionally `z`; a
#'   `dgCMatrix` or file-backed `big.matrix`; or a [fastglm_source()]. Sparse,
#'   mapped, and source designs are read in blocks of rows: each pass performs
#'   one EM step, and the fit then takes Newton steps with the joint observed
#'   information, with the same convergence rule as the dense fit.
#' @param data optional data frame / environment.
#' @param subset,na.action standard model-frame arguments.
#' @param weights optional non-negative prior weights.
#' @param offset optional vector or matrix.  If a 2-column matrix, columns
#'   are taken as `(count_offset, zero_offset)`.
#' @param dist count component distribution: `"poisson"` or `"negbin"`.
#' @param link character, link for the inflation binomial.  One of
#'   `"logit"` (default), `"probit"`, `"cloglog"`, `"log"`.
#' @param init.theta optional positive scalar starting value for the NB
#'   dispersion.  If `NULL`, a method-of-moments pilot is used.
#' @param em.tol,em.maxit EM convergence tolerance and iteration cap.
#' @param tol,maxit IRLS-loop convergence tolerance and iteration cap
#'   (used inside each M-step).
#' @param theta.tol,theta.maxit Brent-loop tolerance / iteration cap for
#'   the inner theta MLE (only used when `dist = "negbin"`).
#' @param model logical; keep the model frame on the result.
#' @param y,x logical; keep the response / design matrices on the result.
#' @param response non-negative integer response for a matrix design.
#' @param z optional inflation-design matrix for a matrix fit; defaults to the
#'   count design.
#' @param threads the number of threads for the compiled computations of this
#'   fit, or `NULL` (default) for the session setting of [fastglm_threads()].
#'   Results are identical for every number of threads.
#' @param trace `TRUE` to print one line per iteration (EM and Newton
#'   iterations, with the iteration, the passes over the data so far, the log
#'   likelihood, the step halvings of the iteration, and the elapsed seconds),
#'   `FALSE` for none, or `NULL` (default) for `getOption("fastglm.trace")`,
#'   which defaults to `TRUE` for a [fastglm_source()] in an interactive
#'   session and `FALSE` otherwise.
#'
#' @returns A list of class `c("fastglm_zi", "fastglm")` with elements
#'   `coefficients` (a list with `count` and `zero`), `se` (likewise),
#'   `vcov` (full, including theta if NB), `loglik`, `theta`, `SE.theta`,
#'   `tau` (posterior P(Z=1|y)), `em_iter`, `newton.iter`, `em.decrement`,
#'   `converged`, `convergence.reason`, and `threads` (the thread setting of
#'   the fit).
#'
#' @details
#' The fit runs EM iterations with SQUAREM acceleration (with `theta` on the
#' log scale) and then safeguarded Newton steps on the observed information.
#' It is reported as converged when the Newton decrement, the log-likelihood
#' increase predicted by one more Newton step, is below `em.tol` times
#' `0.1 + |2 loglik|`; a small change in the log likelihood between EM steps
#' alone is not taken as convergence, because EM can stall or move slowly.
#' Convergence certifies a local maximum (a stationary point with positive
#' definite observed information). Zero-inflated likelihoods can have several
#' local maxima, including fits in which the zero-inflation probability tends
#' to zero over part of the covariate range, and the iteration does not search
#' among them. When `theta` reaches its upper bound with its score pointing
#' beyond it, the fit is the zero-inflated Poisson limit
#' (`convergence.reason = "theta_boundary"`).
#'
#' @examples
#' set.seed(1)
#' n <- 400
#' x  <- rnorm(n)
#' eta_count <- 0.8 + 0.4*x
#' lam <- exp(eta_count)
#' eta_zero <- -0.6 + 0.5*x
#' p_inflate <- plogis(eta_zero)
#' z <- rbinom(n, 1, p_inflate)
#' y <- ifelse(z == 1, 0, rpois(n, lam))
#' df <- data.frame(y = y, x = x)
#' fit <- fastglm_zi(y ~ x, data = df, dist = "poisson")
#' coef(fit, model = "count")
#' coef(fit, model = "zero")
#'
#' @export
fastglm_zi <- function(formula, data, subset, na.action,
                       weights, offset,
                       dist        = c("poisson", "negbin"),
                       link        = c("logit", "probit", "cloglog", "log"),
                       init.theta  = NULL,
                       em.tol      = 1e-8,
                       em.maxit    = 100L,
                       tol         = 1e-9,
                       maxit       = 100L,
                       theta.tol   = 1e-8,
                       theta.maxit = 100L,
                       model = TRUE, y = TRUE, x = FALSE,
                       response = NULL, z = NULL, threads = NULL, trace = NULL)
{
    if (!requireNamespace("Formula", quietly = TRUE))
        stop("Package 'Formula' is required for fastglm_zi(); install it.",
             call. = FALSE)

    dist <- match.arg(dist)
    link <- match.arg(link)
    # A list of count and zero formulas (as stats::step() writes the terms of
    # a two-part model into the call) is the two-part formula.
    formula <- .two_part_formula_arg(formula)
    scope <- .fastglm_scope_threads(threads)
    on.exit(scope$restore(), add = TRUE)
    threads <- scope$threads
    tr <- .fastglm_scope_trace(trace, streamed = inherits(formula, "fastglm_source"))
    on.exit(tr$restore(), add = TRUE)

    cl <- match.call()
    if (inherits(formula, c("dgCMatrix", "big.matrix", "fastglm_source"))) {
        if (!missing(subset) || !missing(na.action))
            stop("subset and na.action apply only to formula fits; prepare matrix or source rows first", call. = FALSE)
        out <- .count_backend_zi(formula, response, z, if (missing(weights)) NULL else weights,
                                 if (missing(offset)) NULL else offset, dist, link, init.theta,
                                 em.tol, em.maxit, tol, maxit, theta.tol, theta.maxit)
        out$call <- cl
        out$threads <- threads
        out$compare.controls <- list(init.theta = init.theta, em.tol = em.tol, em.maxit = em.maxit,
                                     tol = tol, maxit = maxit, theta.tol = theta.tol, theta.maxit = theta.maxit)
        return(out)
    }
    matrix.fit <- is.matrix(formula)
    if (matrix.fit) {
        # Design matrices supplied directly: the count design is 'formula',
        # the inflation design is 'z' (defaulting to the count design).
        if (!missing(subset) || !missing(na.action))
            stop("subset and na.action apply only to formula fits; prepare matrix rows first", call. = FALSE)
        X_count <- formula
        Z_zero <- if (is.null(z)) X_count else z
        if (!is.matrix(Z_zero)) stop("'z' must be a numeric matrix", call. = FALSE)
        if (is.integer(X_count)) storage.mode(X_count) <- "double"
        if (is.integer(Z_zero)) storage.mode(Z_zero) <- "double"
        if (is.null(response)) stop("supply 'response' with a matrix design", call. = FALSE)
        Y_resp <- response
        if (!is.numeric(Y_resp) || !is.null(dim(Y_resp)) || any(Y_resp < 0))
            stop("'response' must be a non-negative numeric vector.", call. = FALSE)
        n <- length(Y_resp)
        if (nrow(X_count) != n || nrow(Z_zero) != n)
            stop("designs and response must have the same number of rows", call. = FALSE)
        if (ncol(X_count) == 0L || ncol(Z_zero) == 0L) stop("both components require at least one coefficient", call. = FALSE)
        wt <- if (missing(weights) || is.null(weights)) rep(1, n) else weights
        if (!is.numeric(wt) || length(wt) != n || any(wt < 0))
            stop("'weights' must be non-negative, one per row.", call. = FALSE)
        offsets <- .count_backend_offsets(if (missing(offset)) NULL else offset, n)
        f <- NULL; mt_count <- mt_zero <- NULL; mf <- NULL
    } else {
    if (missing(data)) data <- environment(formula)
    f  <- Formula::Formula(formula)
    has_two_rhs <- length(f)[2] >= 2

    mf <- match.call(expand.dots = FALSE)
    mf$formula <- f
    mf$dist <- mf$link <- mf$init.theta <- NULL
    mf$em.tol <- mf$em.maxit <- NULL
    mf$tol <- mf$maxit <- mf$theta.tol <- mf$theta.maxit <- NULL
    mf$model <- mf$y <- mf$x <- mf$threads <- mf$trace <- NULL
    mf[[1L]] <- as.name("model.frame")
    mf <- eval(mf, parent.frame())

    mt_count <- terms(f, data = data, rhs = 1L)
    mt_zero  <- if (has_two_rhs) terms(f, data = data, rhs = 2L) else mt_count

    Y_resp <- model.response(mf, "numeric")
    if (!is.numeric(Y_resp) || any(Y_resp < 0))
        stop("'y' must be non-negative.", call. = FALSE)
    n <- length(Y_resp)

    X_count <- model.matrix(mt_count, mf)
    Z_zero  <- model.matrix(mt_zero,  mf)

    if (ncol(X_count) == 0L || ncol(Z_zero) == 0L) stop("both components require at least one coefficient", call. = FALSE)
    wt <- model.weights(mf)
    if (is.null(wt)) wt <- rep(1, n)
    if (!is.numeric(wt) || any(wt < 0))
        stop("'weights' must be non-negative.", call. = FALSE)

    offsets <- .component_offsets(mf, list(count = mt_count, zero = mt_zero))
    }
    off_count <- offsets$count; off_zero <- offsets$zero
    .validate_glm_data(X_count, Y_resp, wt, off_count)
    .validate_glm_data(Z_zero, Y_resp, wt, off_zero)
    if (any(Y_resp != floor(Y_resp))) stop("count responses must be integers", call. = FALSE)
    .check_iterations(tol, maxit)
    .check_iterations(theta.tol, theta.maxit)

    zero_family <- switch(link,
                          "logit"   = binomial("logit"),
                          "probit"  = binomial("probit"),
                          "cloglog" = binomial("cloglog"),
                          "log"     = binomial("log"))
    zero_fam_code <- switch(link,
                            "logit"   = 3L,
                            "probit"  = 4L,
                            "cloglog" = 5L,
                            "log"     = 6L)
    dist_code <- switch(dist, "poisson" = 0L, "negbin" = 1L)

    count_family <- if (dist == "poisson") poisson("log") else
                    # MASS::negative.binomial(theta) provides the family
                    # callbacks we need; use a dummy theta -- the C++ side
                    # honors fam_code/fam_params directly so the value here
                    # only matters as a fallback.
                    {
                        if (!requireNamespace("MASS", quietly = TRUE))
                            stop("Package 'MASS' is required for dist='negbin' fastglm_zi().",
                                 call. = FALSE)
                        MASS::negative.binomial(theta = 1)
                    }

    init_th <- if (!is.null(init.theta)) {
        if (!is.numeric(init.theta) || length(init.theta) != 1L ||
            !is.finite(init.theta) || init.theta <= 0)
            stop("'init.theta' must be a positive finite scalar.", call. = FALSE)
        init.theta
    } else {
        -1
    }

    res <- .explain_rank(list(count = list(X_count, wt > 0), zero = list(Z_zero, wt > 0)), fit_glm_zi(
        x_count            = X_count,
        z_zero             = Z_zero,
        y                  = as.numeric(Y_resp),
        weights            = wt,
        offset_count       = off_count,
        offset_zero        = off_zero,
        dist_code          = dist_code,
        zero_fam_code      = zero_fam_code,
        init_theta         = as.double(init_th),
        tol                = as.double(tol),
        maxit              = as.integer(maxit),
        em_tol             = as.double(em.tol),
        em_maxit           = as.integer(em.maxit),
        theta_tol          = as.double(theta.tol),
        theta_maxit        = as.integer(theta.maxit),
        var_fun_zero       = zero_family$variance,
        mu_eta_fun_zero    = zero_family$mu.eta,
        linkinv_fun_zero   = zero_family$linkinv,
        dev_resids_fun_zero= zero_family$dev.resids,
        valideta_fun_zero  = zero_family$valideta,
        validmu_fun_zero   = zero_family$validmu,
        var_fun_count      = count_family$variance,
        mu_eta_fun_count   = count_family$mu.eta,
        linkinv_fun_count  = count_family$linkinv,
        dev_resids_fun_count = count_family$dev.resids,
        valideta_fun_count = count_family$valideta,
        validmu_fun_count  = count_family$validmu))

    cn_count <- colnames(X_count); if (is.null(cn_count)) cn_count <- paste0("xc", seq_len(ncol(X_count)))
    cn_zero  <- colnames(Z_zero);  if (is.null(cn_zero))  cn_zero  <- paste0("xz", seq_len(ncol(Z_zero)))
    names(res$coefficients_count) <- cn_count
    names(res$coefficients_zero)  <- cn_zero
    names(res$se_count) <- cn_count
    names(res$se_zero)  <- cn_zero
    if (!is.null(res$vcov_count)) dimnames(res$vcov_count) <- list(cn_count, cn_count)
    if (!is.null(res$vcov_zero))  dimnames(res$vcov_zero)  <- list(cn_zero,  cn_zero)

    coefficients <- list(count = res$coefficients_count,
                         zero  = res$coefficients_zero)
    se           <- list(count = res$se_count, zero = res$se_zero)

    p_c <- length(coefficients$count); p_z <- length(coefficients$zero)
    pp  <- p_c + p_z + (dist == "negbin")
    rn <- c(paste0("count_", cn_count), paste0("zero_", cn_zero))
    if (dist == "negbin") rn <- c(rn, "theta")
    if (NROW(res$vcov_full) == pp) {
        rownames(res$vcov_full) <- colnames(res$vcov_full) <- rn
    }

    out <- list(
        coefficients   = coefficients,
        se             = se,
        vcov           = res$vcov_full,
        loglik         = res$loglik,
        theta          = res$theta,
        SE.theta       = res[["SE.theta"]],
        tau            = res$tau,
        em_iter        = res$em_iter,
        converged      = res$converged,
        n              = res$n,
        df.residual    = sum(wt > 0) - res$df,
        dist           = dist,
        link           = link,
        formula        = f,
        terms          = if (!matrix.fit) list(count = mt_count, zero = mt_zero),
        assign         = list(count=attr(X_count,"assign"),zero=attr(Z_zero,"assign")),
        levels         = if (!matrix.fit) lapply(mf[vapply(mf, is.factor, logical(1))], levels),
        na.action      = if (!matrix.fit) attr(mf, "na.action"),
        contrasts      = list(count = attr(X_count, "contrasts"),
                              zero  = attr(Z_zero,  "contrasts")),
        weights        = wt,
        offset         = list(count = off_count, zero = off_zero),
        eta_count      = res$eta_count,
        mu_count       = res$mu_count,
        eta_zero       = res$eta_zero,
        call           = cl,
        threads        = threads
    )
    out$vcov.full <- out$vcov
    out$vcov <- out$vcov[seq_len(p_c + p_z), seq_len(p_c + p_z), drop = FALSE]
    if (!out$converged) warning("two-component model did not converge", call. = FALSE)
    if (any(!is.finite(diag(out$vcov)))) {
        if (.zi_diverging_zero(coefficients$zero, se$zero)) warning(.zi_diverging_message, call. = FALSE)
        else warning("observed information is not positive definite; covariance is unavailable", call. = FALSE)
    }
    if (model && !matrix.fit) out$model <- mf
    if (y)     out$y     <- Y_resp
    # A matrix fit has no terms, so its designs are kept for prediction and
    # inference.
    if (x || matrix.fit) out$x <- list(count = X_count, zero = Z_zero)
    class(out) <- "fastglm_zi"
    out$compare.controls <- list(init.theta = init.theta, em.tol = em.tol, em.maxit = em.maxit,
                                 tol = tol, maxit = maxit, theta.tol = theta.tol, theta.maxit = theta.maxit)
    out$theta.estimated <- dist=="negbin"
    out$theta.boundary <- .count_theta_boundary(out)
    if(out$theta.boundary) {
        out$SE.theta<-NA_real_
        out$vcov.full[,]<-NA_real_;out$vcov[,]<-NA_real_
        warning(if(isTRUE(res$theta.at.bound) && out$theta>1)
                    "theta is at its upper bound: the log likelihood is highest in the zero-inflated Poisson limit (theta = Inf); regular mixture covariance is unavailable"
                else "theta is on a numerical boundary; regular mixture covariance is unavailable",call.=FALSE)
    }
    # Convergence is certified by the Newton decrement after the EM iterations
    # (see src/fit_glm_zi.cpp); em.decrement is that decrement.
    out$newton.iter <- res$newton.iter
    out$em.decrement <- res$em.decrement
    out$convergence.reason <- if(isTRUE(out$converged)) {
        if(isTRUE(res$theta.at.bound)) "theta_boundary" else "converged"
    } else "not_converged"
    out
}

# Large coefficients of the zero component without standard errors: the
# likelihood increases as some of them tend to infinity.
.zi_diverging_zero <- function(gamma, se)
    any(!is.finite(se)) && any(abs(gamma) > 10)
.zi_diverging_message <- paste("some coefficients of the zero component appear to be infinite,",
    "because the predictors separate the rows with and without additional zeros;",
    "standard errors are unavailable, and fewer predictors for the zeros may be needed")

#' @export
coef.fastglm_zi <- function(object, model = c("full", "count", "zero"), ...)
{
    model <- match.arg(model)
    if (model == "full") {
        cn <- names(object$coefficients$count)
        zn <- names(object$coefficients$zero)
        out <- c(object$coefficients$count, object$coefficients$zero)
        names(out) <- c(paste0("count_", cn), paste0("zero_", zn))
        return(out)
    }
    object$coefficients[[model]]
}

#' @export
vcov.fastglm_zi <- function(object, model = c("full", "count", "zero"), full = FALSE,
                           type=NULL,cluster=NULL,...)
{
    scope <- .fastglm_scope_fit_threads(object)
    on.exit(scope$restore(), add = TRUE)
    model <- match.arg(model)
    if(!is.null(type) || !is.null(cluster)) {
        v <- fastglm_vcov(object,if(is.null(type)) "HC0" else type,cluster=cluster,full=full,...)
        if(model=="full") return(v)
        p <- length(object$coefficients$count)
        i <- if(model=="count") seq_len(p) else p+seq_along(object$coefficients$zero)
        return(v[i,i,drop=FALSE])
    }
    if (full) return(object$vcov.full)
    if (model == "full") return(object$vcov)
    p_c <- length(object$coefficients$count)
    p_z <- length(object$coefficients$zero)
    if (model == "count") return(object$vcov[seq_len(p_c), seq_len(p_c), drop = FALSE])
    object$vcov[p_c + seq_len(p_z), p_c + seq_len(p_z), drop = FALSE]
}

#' @export
logLik.fastglm_zi <- function(object, ...)
{
    df <- length(object$coefficients$count) + length(object$coefficients$zero) +
          (object$dist == "negbin")
    structure(object$loglik, df = df, nobs = nobs(object),
              class = "logLik")
}

#' @exportS3Method print fastglm_zi
print.fastglm_zi <- function(x, digits = max(3, getOption("digits") - 3), ...)
{
    digits <- .fastglm_print_digits(digits)
    .fastglm_print_header("Zero-inflated regression",x$call)
    .fastglm_print_field("Count distribution",x$dist)
    .fastglm_print_field("Binary link",x$link)
    .fastglm_print_coefficients(x$coefficients$count,"Count coefficients",digits,...)
    .fastglm_print_coefficients(x$coefficients$zero,"Zero-inflation coefficients",digits,...)
    cat("\n")
    if(x$dist=="negbin") .fastglm_print_table(data.frame(Theta=x$theta,`Std. Error`=x$SE.theta,check.names=FALSE),max(digits,4L))
    .fastglm_print_field("Log-likelihood",format(round(x$loglik,2),nsmall=2))
    .fastglm_print_convergence(x$converged,x$em_iter)
    invisible(x)
}
