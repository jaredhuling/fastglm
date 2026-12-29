# Simulation study of the vignette "Convergence and numerical stability".
#   Rscript study.R <data sets per setting> <processes>
# Writes results_settings.csv and results_negbin.csv, with one row for each fit.
#
# All fits are compared by one log likelihood, which is computed here from the estimated coefficients. For generalized linear models it is
# minus half the deviance. The reference is the best value among an independent optimizer and all fits to the same data.
# The other functions are used with their default settings, and also with valid starting values and a large limit on the number of iterations.
suppressPackageStartupMessages({library(fastglm); library(Matrix); library(MASS); library(pscl); library(ordinal); library(logbin); library(CVXR)})
a <- commandArgs(TRUE); B <- as.integer(a[1]); cores <- as.integer(a[2]); RNGkind("L'Ecuyer-CMRG")

glm_data <- function(x, y, family) list(x = x, y = y, family = family)

# ---- settings
settings <- list(
  S1 = list(label = "Poisson regression, identity link, prior weights", model = "glm",
    gen = function(seed) {
      set.seed(seed); n <- 1500
      x1 <- runif(n); x2 <- runif(n); x3 <- rbinom(n, 1, 0.4); x4 <- runif(n)
      mu <- pmax(0.3 + 2 * x1 - 1.6 * x2 + 0.5 * x3 - 0.4 * x4, 0.03)
      d <- glm_data(cbind(1, x1, x2, x3, x4), rpois(n, mu), stats::poisson("identity"))
      d$weights <- sample(1:3, n, replace = TRUE); d$offset <- rep(0, n); d
    }),
  S2 = list(label = "Poisson regression, square-root link, offset", model = "glm",
    gen = function(seed) {
      set.seed(seed); n <- 1200
      x <- matrix(runif(n * 3, -1, 1), n, 3); o <- runif(n, 0, 0.2)
      mu <- pmax(o + 0.8 + drop(x %*% c(0.9, -0.7, 0.3)), 0.05)^2
      d <- glm_data(cbind(1, x), rpois(n, mu), stats::poisson("sqrt"))
      d$weights <- rep(1, n); d$offset <- o; d
    }),
  S3 = list(label = "Binomial regression, identity link", model = "glm",
    gen = function(seed) {
      set.seed(seed); n <- 1500
      x <- matrix(runif(n * 3, -1, 1), n, 3)
      p <- pmin(pmax(0.5 + drop(x %*% c(0.6, -0.5, 0.2)), 0.01), 0.99)
      d <- glm_data(cbind(1, x), rbinom(n, 1, p), stats::binomial("identity"))
      d$weights <- rep(1, n); d$offset <- rep(0, n); d
    }),
  S4 = list(label = "Log-binomial regression", model = "glm",
    gen = function(seed) {
      set.seed(seed); n <- 1500
      x1 <- rnorm(n); x2 <- rnorm(n); x3 <- rbinom(n, 1, 0.5); x4 <- runif(n)
      risk <- pmin(exp(-0.9 + 0.5 * x1 + 0.3 * x2 + 0.4 * x3 - 0.2 * x4), 1)
      d <- glm_data(cbind(1, x1, x2, x3, x4), rbinom(n, 1, risk), stats::binomial("log"))
      d$weights <- rep(1, n); d$offset <- rep(0, n); d
    }),
  S5 = list(label = "Gamma regression, inverse link (interior)", model = "glm",
    gen = function(seed) {
      set.seed(seed); n <- 1000
      x <- matrix(runif(n * 4), n, 4)
      m <- 1 / (1 + drop(x %*% c(0.6, -0.3, 0.4, 0.2)))
      d <- glm_data(cbind(1, x), stats::rgamma(n, shape = 2, scale = m / 2), stats::Gamma("inverse"))
      d$weights <- rep(1, n); d$offset <- rep(0, n); d
    }),
  S6 = list(label = "Logistic regression (interior)", model = "glm",
    gen = function(seed) {
      set.seed(seed); n <- 3000
      x <- matrix(rnorm(n * 9), n, 9)
      eta <- -0.5 + 0.3 * drop(x[, 1:5] %*% c(1, -1, 1, -1, 1))
      d <- glm_data(cbind(1, x), rbinom(n, 1, plogis(eta)), stats::binomial())
      d$weights <- rep(1, n); d$offset <- rep(0, n); d
    }),
  S7 = list(label = "Negative binomial, square-root link", model = "nb",
    gen = function(seed) {
      set.seed(seed); n <- 800; x <- matrix(runif(n * 3), n, 3)
      mu <- pmax(0.5 + drop(x %*% c(1.2, -0.9, 0.4)), 0.04)^2
      list(x = cbind(1, x), y = MASS::rnegbin(n, mu = mu, theta = 1.5), link = "sqrt")
    }),
  S8 = list(label = "Negative binomial, identity link", model = "nb",
    gen = function(seed) {
      set.seed(seed); n <- 800; x <- matrix(runif(n * 2), n, 2)
      mu <- pmax(0.6 + drop(x %*% c(2.5, -2)), 0.03)
      list(x = cbind(1, x), y = MASS::rnegbin(n, mu = mu, theta = 3), link = "identity")
    }),
  S9 = list(label = "Negative binomial, log link, near Poisson", model = "nb",
    gen = function(seed) {
      set.seed(seed); n <- 400; x <- matrix(rnorm(n * 11), n, 11)
      beta <- c(1.5, rnorm(11, sd = 0.4)); mu <- exp(pmin(drop(cbind(1, x) %*% beta), 12))
      list(x = cbind(1, x), y = MASS::rnegbin(n, mu = mu, theta = 2000), link = "log")
    }),
  S10 = list(label = "Negative binomial, log link, theta = 0.03", model = "nb",
    gen = function(seed) {
      set.seed(seed); n <- 300; x <- matrix(rnorm(n * 3), n, 3)
      mu <- exp(drop(cbind(1, x) %*% c(0.5, 0.6, -0.4, 0.3)))
      list(x = cbind(1, x), y = MASS::rnegbin(n, mu = mu, theta = 0.03), link = "log")
    }),
  S11 = list(label = "Hurdle negative binomial, theta = 0.15", model = "hurdle",
    gen = function(seed) {
      set.seed(seed); n <- 600
      d <- data.frame(x1 = rnorm(n), x2 = rnorm(n), x3 = rnorm(n), w1 = rnorm(n), w2 = rnorm(n))
      mu <- exp(drop(cbind(1, d$x1, d$x2, d$x3) %*% c(0.8, 0.5, -0.4, 0.3)))
      nonzero <- rbinom(n, 1, plogis(0.4 + 0.6 * d$w1 - 0.5 * d$w2)) == 1
      y <- integer(n)
      for (i in which(nonzero)) { repeat { v <- stats::rnbinom(1, size = 0.15, mu = mu[i]); if (v > 0) break }; y[i] <- v }
      d$y <- y; list(data = d, count = ~ x1 + x2 + x3, zero = ~ w1 + w2)
    }),
  S12 = list(label = "Zero-inflated negative binomial, theta = 1.2", model = "zi",
    gen = function(seed) {
      set.seed(seed); n <- 600; x <- rnorm(n); w <- rnorm(n)
      yc <- stats::rnbinom(n, size = 1.2, mu = exp(-0.8 + 0.4 * x))
      y <- ifelse(rbinom(n, 1, plogis(-0.6 + 0.6 * w)) == 1, 0, yc)
      list(data = data.frame(y, x, w), dist = "negbin")
    }),
  S13 = list(label = "Zero-inflated Poisson", model = "zi",
    gen = function(seed) {
      set.seed(seed); n <- 800; x <- rnorm(n); w <- rnorm(n)
      yc <- stats::rpois(n, exp(0.5 + 0.4 * x))
      y <- ifelse(rbinom(n, 1, plogis(-1.5 + 0.5 * w)) == 1, 0, yc)
      list(data = data.frame(y, x, w), dist = "poisson")
    }),
  S14 = list(label = "Partial proportional odds, logit link", model = "ordinal",
    gen = function(seed) {
      set.seed(seed); n <- 300
      X <- matrix(rnorm(n * 2), n, 2, dimnames = list(NULL, c("x1", "x2"))); z <- runif(n, -2, 2)
      E <- outer(rep(1, n), c(-1, 0, 1)) - drop(X %*% c(0.5, -0.5)) - outer(z, c(0, 0.2, 0.5))
      C <- plogis(E); stopifnot(all(t(apply(C, 1, diff)) >= 0))
      list(X = X, z = z, y = 1L + rowSums(runif(n) > C), link = "logit")
    }),
  S15 = list(label = "Partial proportional odds, probit link", model = "ordinal",
    gen = function(seed) {
      set.seed(seed); n <- 250
      X <- matrix(rnorm(n * 2), n, 2, dimnames = list(NULL, c("x1", "x2"))); z <- rbinom(n, 1, 0.3)
      E <- outer(rep(1, n), c(-1, 0, 1)) - drop(X %*% c(0.4, -0.4)) - outer(z, c(0, 0, 0.9))
      C <- pnorm(E); stopifnot(all(t(apply(C, 1, diff)) >= 0))
      list(X = X, z = z, y = 1L + rowSums(runif(n) > C), link = "probit")
    })
)

# ---- log likelihoods and independent optimizers
glm_crit <- function(d, b) {
  if (is.null(b) || anyNA(b) || !all(is.finite(b))) return(-Inf)
  eta <- drop(d$x %*% b) + d$offset; mu <- d$family$linkinv(eta)
  ok <- isTRUE(d$family$valideta(eta)) && isTRUE(d$family$validmu(mu)) && all(is.finite(mu))
  if (!ok) return(-Inf)
  -sum(d$family$dev.resids(d$y, mu, d$weights))
}
valid_start <- function(d) c(d$family$linkfun(sum(d$weights * d$y) / sum(d$weights)) - mean(d$offset), rep(0, ncol(d$x) - 1L))
glm_reference <- function(d) {
  fam <- d$family; key <- paste(fam$family, fam$link)
  b <- Variable(ncol(d$x)); eta <- d$x %*% b + d$offset; y <- d$y; w <- d$weights
  pos <- y > 0
  prob <- switch(key,
    "poisson identity" = Problem(Minimize(sum(w * eta) - sum((w * y)[pos] * log(eta[pos]))), list(eta >= 0)),
    "poisson sqrt" = Problem(Minimize(sum(w * eta^2) - 2 * sum((w * y)[pos] * log(eta[pos]))), list(eta >= 0)),
    "binomial identity" = Problem(Minimize(-sum(w[y == 1] * log(eta[y == 1])) - sum(w[y == 0] * log(1 - eta[y == 0]))),
                                  list(eta >= 0, eta <= 1)),
    "binomial log" = Problem(Minimize(-sum(w[y == 1] * eta[y == 1]) - sum(w[y == 0] * log(1 - exp(eta[y == 0])))),
                             list(eta <= 0)),
    "Gamma inverse" = Problem(Minimize(sum(w * y * eta) - sum(w * log(eta))), list(eta >= 0)),
    "binomial logit" = Problem(Minimize(sum(w * logistic(eta)) - sum(w * y * eta))))
  # CLARABEL as specified; when it fails, the same convex program is solved
  # with ECOS, then SCS (harness detail recorded in the results notes).
  bc <- NULL
  for (solver in c("CLARABEL", "ECOS", "SCS")) {
    ok <- tryCatch({ psolve(prob, solver = solver); TRUE }, error = function(e) FALSE)
    if (ok) bc <- tryCatch(drop(value(b)), error = function(e) NULL)
    if (!is.null(bc) && !anyNA(bc)) break
  }
  if (is.null(bc) || anyNA(bc)) return(-Inf)
  ybar <- sum(w * y) / sum(w)
  b_int <- c(fam$linkfun(ybar) - mean(d$offset), rep(0, ncol(d$x) - 1L))
  max(vapply(c(0, 1e-9, 1e-7, 1e-5), function(e) glm_crit(d, (1 - e) * bc + e * b_int), 0))
}

nb_inv <- function(link) switch(link, log = exp, sqrt = function(e) e^2, identity = identity)
nb_ll <- function(d, b, theta) {
  if (is.null(b) || anyNA(b) || !all(is.finite(b)) || !(theta > 0)) return(-Inf)
  eta <- drop(d$x %*% b)
  if (d$link != "log" && any(eta < 0)) return(-Inf)
  mu <- nb_inv(d$link)(eta)
  v <- sum(dnbinom(d$y, size = theta, mu = mu, log = TRUE)); if (is.finite(v)) v else -Inf
}
nb_reference <- function(d, mass_fit) {
  p <- ncol(d$x); best <- -Inf
  nll <- function(par) { v <- -nb_ll(d, par[1:p], exp(par[p + 1])); if (is.finite(v)) v else 1e10 }
  gr <- function(par) numDeriv::grad(nll, par, method = "simple", method.args = list(eps = 1e-8))
  inv_link <- switch(d$link, log = log, sqrt = sqrt, identity = identity)
  b0 <- c(inv_link(mean(d$y)), rep(0, p - 1))
  starts <- list(c(b0, 0))
  if (!is.null(mass_fit) && !FALSE && is.finite(mass_fit$theta))
    starts[[2]] <- c(unname(coef(mass_fit)), log(mass_fit$theta))
  if (d$link == "log") {
    pf <- stats::glm.fit(d$x, d$y, family = poisson(), control = list(epsilon = 1e-12, maxit = 100))
    starts[[length(starts) + 1]] <- c(pf$coefficients, 0)
    best <- max(best, sum(dpois(d$y, pf$fitted.values, log = TRUE)))        # theta = Inf candidate
    for (s in starts) {
      o <- tryCatch(optim(s, nll, gr, method = "BFGS", control = list(reltol = 1e-15, maxit = 5000)), error = function(e) NULL)
      if (!is.null(o)) best <- max(best, -o$value)
    }
  } else {
    pc <- glm_reference(list(x = d$x, y = d$y, family = poisson(d$link), weights = rep(1, length(d$y)),
                             offset = rep(0, length(d$y))))
    # Poisson-limit candidate: convert minus deviance to the log likelihood.
    if (is.finite(pc)) {
      sat <- sum(dpois(d$y, d$y, log = TRUE)); best <- max(best, sat + pc / 2)
    }
    for (s in starts) {
      o <- tryCatch(nloptr::nloptr(s, nll, eval_grad_f = gr,
        eval_g_ineq = function(par) -drop(d$x %*% par[1:p]), eval_jac_g_ineq = function(par) cbind(-d$x, 0),
        opts = list(algorithm = "NLOPT_LD_SLSQP", xtol_rel = 1e-12, ftol_rel = 1e-15, maxeval = 5000)), error = function(e) NULL)
      if (!is.null(o) && is.finite(o$objective) && o$objective < 1e10) best <- max(best, -o$objective)
    }
  }
  best
}

tnb_ll <- function(X, y, b, theta) {
  if (is.null(b) || anyNA(b) || !(theta > 0)) return(-Inf)
  mu <- exp(drop(X %*% b))
  v <- sum(dnbinom(y, size = theta, mu = mu, log = TRUE) - log(-expm1(dnbinom(0, size = theta, mu = mu, log = TRUE))))
  if (is.finite(v)) v else -Inf
}
hurdle_reference <- function(X, y, pscl_fit) {
  p <- ncol(X); nll <- function(par) { v <- -tnb_ll(X, y, par[1:p], exp(par[p + 1])); if (is.finite(v)) v else 1e10 }
  starts <- list(c(log(mean(y)), rep(0, p - 1), 0))
  if (!is.null(pscl_fit) && !FALSE) starts[[2]] <- c(unname(coef(pscl_fit, "count")), log(pscl_fit$theta["count"]))
  max(vapply(starts, function(s) {
    o <- tryCatch(optim(s, nll, function(par) numDeriv::grad(nll, par), method = "BFGS",
                        control = list(reltol = 1e-15, maxit = 5000)), error = function(e) NULL)
    if (is.null(o)) -Inf else -o$value
  }, 0))
}

zi_ll <- function(d, gam, b, theta) {
  X <- cbind(1, d$data$x); Z <- cbind(1, d$data$w); y <- d$data$y
  if (anyNA(c(gam, b)) || (d$dist == "negbin" && !(theta > 0))) return(-Inf)
  pz <- plogis(drop(Z %*% gam)); mu <- exp(drop(X %*% b))
  lf <- if (d$dist == "negbin") dnbinom(y, size = theta, mu = mu, log = TRUE) else dpois(y, mu, log = TRUE)
  v <- sum(ifelse(y == 0, log(pz + (1 - pz) * exp(lf)), log1p(-pz) + lf)); if (is.finite(v)) v else -Inf
}
zi_unpack <- function(d, par) list(gam = par[1:2], b = par[3:4], theta = if (d$dist == "negbin") exp(par[5]) else NA)
zi_nll <- function(d) function(par) { u <- zi_unpack(d, par); v <- -zi_ll(d, u$gam, u$b, u$theta); if (is.finite(v)) v else 1e10 }
zi_reference <- function(d) {
  nll <- zi_nll(d); np <- if (d$dist == "negbin") 5 else 4
  g0 <- coef(glm(I(y == 0) ~ w, binomial, d$data)); b0 <- coef(glm(y ~ x, poisson, d$data))
  set.seed(sum(d$data$y) + 7L)
  starts <- list(rep(0, np), c(g0, b0, if (np == 5) 0), rnorm(np, sd = 0.5))
  best <- -Inf
  for (s in starts) {
    o <- tryCatch(optim(s, nll, function(par) numDeriv::grad(nll, par), method = "BFGS",
                        control = list(reltol = 1e-15, maxit = 5000)), error = function(e) NULL)
    if (!is.null(o)) {
      o <- tryCatch(optim(o$par, nll, function(par) numDeriv::grad(nll, par), method = "BFGS",
                          control = list(reltol = 1e-15, maxit = 5000)), error = function(e) o)
      best <- max(best, -o$value)
    }
  }
  for (ctrl in list(pscl::zeroinfl.control(), pscl::zeroinfl.control(EM = TRUE, reltol = 1e-14))) {
    m <- tryCatch(suppressWarnings(pscl::zeroinfl(y ~ x | w, data = d$data, dist = d$dist, control = ctrl)), error = function(e) NULL)
    if (!is.null(m)) best <- max(best, zi_ll(d, unname(coef(m, "zero")), unname(coef(m, "count")), if (d$dist == "negbin") m$theta else NA))
  }
  best
}

# Independent ordinal log likelihood and gradient (copied from dev/audit_ordinal/ref_lik.R,
# where it matched MASS::polr, ordinal::clm, and fastglm to 1e-13, and its gradient
# matched finite differences to 1e-7). Used for e07 reference maxima.
# Independent reference log-likelihood and gradient for cumulative-link models
# (proportional and partial proportional odds). Written from the model
# definition, not from fastglm code.
#   P(Y <= k | x, z) = F(eta_k),  eta_k = alpha_k - x'beta - z'gamma_k,  k = 1..q
# theta = c(alpha (q), beta (pc), gamma (q*pn, threshold-major, then column)).

link_fun <- function(link) switch(link,
  logit = list(F = function(e, lower = TRUE, log = FALSE) plogis(e, lower.tail = lower, log.p = log),
               f = dlogis),
  probit = list(F = function(e, lower = TRUE, log = FALSE) pnorm(e, lower.tail = lower, log.p = log),
                f = dnorm))

unpack <- function(theta, q, pc, pn) {
  list(alpha = theta[seq_len(q)], beta = theta[q + seq_len(pc)],
       gamma = matrix(theta[q + pc + seq_len(q * pn)], pn, q))
}

# matrix of cumulative predictors, n x q
cum_eta <- function(theta, X, Z, q) {
  pc <- ncol(X); pn <- if (is.null(Z)) 0L else ncol(Z)
  u <- unpack(theta, q, pc, pn)
  loc <- if (pc) drop(X %*% u$beta) else numeric(nrow(X))
  E <- matrix(u$alpha, nrow(X), q, byrow = TRUE) - loc
  if (pn) E <- E - Z %*% u$gamma
  E
}

row_gaps <- function(theta, X, Z, q) {
  E <- cum_eta(theta, X, Z, q)
  if (q < 2) return(Inf)
  E[, -1, drop = FALSE] - E[, -q, drop = FALSE]
}

# log-likelihood; -Inf when any observed category has nonpositive probability
ref_ll <- function(theta, X, Z, y, q, link) {
  L <- link_fun(link)
  if (!all(is.finite(theta))) return(-Inf)
  E <- cum_eta(theta, X, Z, q)
  if (!all(is.finite(E))) return(-Inf)
  n <- length(y)
  # the model is valid only if cumulative predictors are ordered on every row
  if (q > 1 && any(E[, -1, drop = FALSE] - E[, -q, drop = FALSE] < 0)) return(-Inf)
  up <- ifelse(y <= q, E[cbind(seq_len(n), pmin(y, q))], Inf)
  lo <- ifelse(y >= 2, E[cbind(seq_len(n), pmax(y - 1, 1))], -Inf)
  if (any(up <= lo)) return(-Inf)
  # stable difference: use lower tail when the interval is left of zero
  left <- up <= 0
  p <- numeric(n)
  p[left] <- L$F(up[left]) - L$F(lo[left])
  p[!left] <- L$F(lo[!left], lower = FALSE) - L$F(up[!left], lower = FALSE)
  if (any(!(p > 0))) return(-Inf)
  sum(log(p))
}

ref_grad <- function(theta, X, Z, y, q, link) {
  L <- link_fun(link)
  pc <- ncol(X); pn <- if (is.null(Z)) 0L else ncol(Z)
  E <- cum_eta(theta, X, Z, q)
  n <- length(y)
  up <- ifelse(y <= q, E[cbind(seq_len(n), pmin(y, q))], Inf)
  lo <- ifelse(y >= 2, E[cbind(seq_len(n), pmax(y - 1, 1))], -Inf)
  left <- up <= 0
  p <- numeric(n)
  p[left] <- L$F(up[left]) - L$F(lo[left])
  p[!left] <- L$F(lo[!left], lower = FALSE) - L$F(up[!left], lower = FALSE)
  du <- ifelse(is.finite(up), L$f(up), 0) / p      # d ll / d up
  dl <- -ifelse(is.finite(lo), L$f(lo), 0) / p     # d ll / d lo
  # D[i, k] = d ll_i / d eta_k
  D <- matrix(0, n, q)
  iu <- which(y <= q); D[cbind(iu, y[iu])] <- D[cbind(iu, y[iu])] + du[iu]
  il <- which(y >= 2); D[cbind(il, y[il] - 1)] <- D[cbind(il, y[il] - 1)] + dl[il]
  g <- colSums(D)
  if (pc) g <- c(g, -drop(crossprod(X, rowSums(D))))
  if (pn) g <- c(g, -as.vector(crossprod(Z, D)))
  g
}

# PO reference by unconstrained BFGS on (alpha_1, log increments, beta)
po_optim <- function(start, X, y, q, link) {
  to_theta <- function(par) c(cumsum(c(par[1], exp(par[seq_len(q - 1) + 1]))), par[-seq_len(q)])
  from_theta <- function(th) c(th[1], log(diff(th[seq_len(q)])), th[-seq_len(q)])
  f <- function(par) { v <- -ref_ll(to_theta(par), X, NULL, y, q, link); if (is.finite(v)) v else 1e100 }
  gr <- function(par) {
    th <- to_theta(par); g <- -ref_grad(th, X, NULL, y, q, link)
    g[!is.finite(g)] <- 0
    ga <- g[seq_len(q)]
    # d alpha_k / d par_1 = 1; d alpha_k / d par_{j+1} = exp(par_{j+1}) for k >= j+1
    gpar <- c(sum(ga), if (q > 1) sapply(seq_len(q - 1), function(j) exp(par[j + 1]) * sum(ga[(j + 1):q])),
              g[-seq_len(q)])
    gpar
  }
  par <- from_theta(start)
  for (r in 1:3) {
    o <- optim(par, f, gr, method = "BFGS", control = list(maxit = 20000, reltol = 1e-16))
    par <- o$par
  }
  to_theta(par)
}

# Partial PO reference: log-barrier homotopy over the linear ordering
# constraints (constrOptim, decreasing mu), feasible interior start.
ppo_constr <- function(start, X, Z, y, q, link) {
  pc <- ncol(X); pn <- ncol(Z); d <- q + pc + q * pn
  # gap_{i,s} = alpha_s - alpha_{s-1} - z_i'(gamma_s - gamma_{s-1}) >= 0
  zu <- unique(Z)
  ui <- NULL
  for (s in 2:q) for (r in seq_len(nrow(zu))) {
    a <- numeric(d); a[s] <- 1; a[s - 1] <- -1
    a[q + pc + (s - 1) * pn + seq_len(pn)] <- -zu[r, ]
    a[q + pc + (s - 2) * pn + seq_len(pn)] <- zu[r, ]
    ui <- rbind(ui, a)
  }
  ci <- rep(0, nrow(ui))
  f <- function(th) { v <- -ref_ll(th, X, Z, y, q, link); if (is.finite(v)) v else 1e100 }
  gr <- function(th) -ref_grad(th, X, Z, y, q, link)
  th <- start
  for (mu in 10^-(2:11)) {
    o <- try(constrOptim(th, f, gr, ui, ci, mu = mu, method = "BFGS",
                         control = list(maxit = 5000, reltol = 1e-14),
                         outer.iterations = 500, outer.eps = 1e-14), silent = TRUE)
    if (inherits(o, "try-error")) break
    if (all(ui %*% o$par - ci > 0)) th <- o$par
  }
  th
}

ord_reference <- function(d) {
  q <- 3L; Fq <- if (d$link == "logit") qlogis else qnorm
  a0 <- Fq(cumsum(tabulate(d$y, 4))[1:q] / length(d$y))
  starts <- list(c(a0, 0, 0, 0, 0, 0))
  pr <- tryCatch(MASS::polr(ordered(d$y) ~ d$X, method = if (d$link == "logit") "logistic" else "probit"), error = function(e) NULL)
  if (!is.null(pr)) starts[[2]] <- c(unname(pr$zeta), unname(pr$coefficients), 0, 0, 0)
  max(vapply(starts, function(s) {
    th <- tryCatch(ppo_constr(s, d$X, matrix(d$z), d$y, q, d$link), error = function(e) NULL)
    if (is.null(th)) -Inf else ref_ll(th, d$X, matrix(d$z), d$y, q, d$link)
  }, 0))
}


# ---- fits
fit_row <- function(method, expr, value) {
  w <- character(); f <- withCallingHandlers(tryCatch(expr, error = function(e) structure(conditionMessage(e), class = "failed")),
                                             warning = function(m) { w <<- c(w, conditionMessage(m)); invokeRestart("muffleWarning") })
  failed <- inherits(f, "failed"); one <- function(x) if (failed || is.null(x)) NA else x[1]
  data.frame(method = method, loglik = if (failed) NA else tryCatch(value(f), error = function(e) -Inf), error = failed,
             converged = if (failed) NA else if (inherits(f, "clm")) f$convergence$code == 0 else isTRUE(f$converged),
             reason = one(f_get(f, "convergence.reason")), warned = length(w) > 0, message = substr(gsub("[\r\n]+", " ", paste(unique(c(if (failed) unclass(f), w)), collapse = " | ")), 1, 200))
}
f_get <- function(f, name) if (is.list(f)) f[[name]] else NULL
fits_glm <- function(d) {
  v <- function(f) glm_crit(d, unname(coef(f))) / 2; v_fit <- function(f) glm_crit(d, unname(f$coefficients)) / 2; s <- valid_start(d); long <- list(maxit = 10000)
  out <- rbind(fit_row("fastglm", fastglm(d$x, d$y, family = d$family, weights = d$weights, offset = d$offset), v_fit),
    fit_row("fastglm_sparse", fastglm(as(d$x, "dgCMatrix"), d$y, family = d$family, weights = d$weights, offset = d$offset, method = "llt"), v_fit),
    fit_row("standard", stats::glm.fit(d$x, d$y, weights = d$weights, offset = d$offset, family = d$family), v_fit),
    fit_row("standard_adjusted", stats::glm.fit(d$x, d$y, weights = d$weights, offset = d$offset, family = d$family, start = s, control = long), v_fit),
    fit_row("glm2_adjusted", glm2::glm.fit2(d$x, d$y, weights = d$weights, offset = d$offset, family = d$family, start = s, control = long), v_fit))
  if (paste(d$family$family, d$family$link) == "binomial log") { # the method "ab" has the same restrictions as glm(); the default method is stricter
    z <- data.frame(y = d$y, v = I(d$x[, -1])); z <- data.frame(y = d$y, d$x[, -1]); names(z)[-1] <- paste0("v", seq_len(ncol(z) - 1))
    out <- rbind(out, fit_row("logbin", logbin::logbin(reformulate(names(z)[-1], "y"), data = z, method = "ab", start = s), v))
  }
  list(out, glm_reference(d) / 2)
}
fits_nb <- function(d) {
  v <- function(f) { th <- f$theta; b <- unname(coef(f)); nb_ll(d, b, th) }; z <- data.frame(y = d$y, d$x[, -1, drop = FALSE]); L <- as.name(d$link); mf <- NULL
  s <- if (d$link == "log") NULL else c(poisson(d$link)$linkfun(mean(d$y)), rep(0, ncol(d$x) - 1L))
  out <- rbind(fit_row("fastglm", fastglm_nb(d$x, d$y, link = d$link), v),
    fit_row("standard", mf <- eval(bquote(MASS::glm.nb(y ~ ., data = z, link = .(L)))), v),
    fit_row("standard_adjusted", eval(bquote(MASS::glm.nb(y ~ ., data = z, link = .(L), start = .(s), control = glm.control(maxit = 1000)))), v))
  list(out, nb_reference(d, mf))
}
fits_hurdle <- function(d) {
  pos <- d$data$y > 0; X <- model.matrix(d$count, d$data)[pos, , drop = FALSE]; y <- d$data$y[pos]; m <- y ~ x1 + x2 + x3 | w1 + w2; pf <- NULL
  out <- rbind(fit_row("fastglm", fastglm_hurdle(m, d$data, dist = "negbin"), function(f) tnb_ll(X, y, unname(coef(f, "positive")), f$theta)),
    fit_row("standard", pf <- pscl::hurdle(m, d$data, dist = "negbin"), function(f) tnb_ll(X, y, unname(coef(f, "count")), unname(f$theta["count"]))))
  list(out, hurdle_reference(X, y, pf))
}
fits_zi <- function(d) {
  v <- function(f) zi_ll(d, unname(coef(f, model = "zero")), unname(coef(f, model = "count")), if (d$dist == "negbin") unname(f$theta) else NA)
  list(rbind(fit_row("fastglm", fastglm_zi(y ~ x | w, data = d$data, dist = d$dist), v),
             fit_row("standard", pscl::zeroinfl(y ~ x | w, data = d$data, dist = d$dist), v)), zi_reference(d))
}
fits_ordinal <- function(d) {
  q <- 3L; XA <- cbind(d$X, z = d$z); yf <- ordered(d$y, levels = 1:4); z <- data.frame(yf, d$X, z = d$z); v <- function(th) ref_ll(th, d$X, matrix(d$z), d$y, q, d$link)
  vc <- function(f) { a <- unname(f$alpha); v(c(a[1:q], unname(f$beta), -a[q + 1:q])) }
  list(rbind(fit_row("fastglm", fastglm_ordinal(XA, yf, link = d$link, nonparallel = "z"), function(f) v(unname(f$coefficients))),
             fit_row("standard", ordinal::clm(yf ~ x1 + x2, nominal = ~ z, link = d$link, data = z), vc),
             fit_row("standard_adjusted", ordinal::clm(yf ~ x1 + x2, nominal = ~ z, link = d$link, data = z, control = ordinal::clm.control(maxIter = 1000L, maxLineIter = 100L)), vc)), ord_reference(d))
}
one <- function(setting, spec, i, seed) tryCatch({
  d <- spec$gen(seed); r <- switch(spec$model, glm = fits_glm(d), nb = fits_nb(d), hurdle = fits_hurdle(d), zi = fits_zi(d), ordinal = fits_ordinal(d))
  data.frame(setting, data_set = i, r[[1]], best = max(r[[1]]$loglik, r[[2]], na.rm = TRUE), reference = r[[2]])
}, error = function(e) stop(setting, " ", i, ": ", conditionMessage(e)))
study <- function(S, offset, file) {
  J <- expand.grid(i = seq_len(B), j = seq_along(S)); r <- parallel::mclapply(seq_len(nrow(J)), function(k) one(names(S)[J$j[k]], S[[J$j[k]]], J$i[k], offset + 10000L * J$j[k] + J$i[k]), mc.cores = cores, mc.preschedule = FALSE)
  bad <- vapply(r, inherits, TRUE, "try-error"); if (any(bad)) print(unlist(r[bad])); r <- do.call(rbind, r[!bad]); r$loglik <- signif(r$loglik, 12); r$best <- signif(r$best, 12); r$reference <- signif(r$reference, 12); write.csv(r, file, row.names = FALSE); cat(file, nrow(r), "fits\n"); r
}

negbin <- function(n, p, theta, coef_sd, intercept = 1, collinear = FALSE, outliers = 0) list(model = "nb", gen = function(seed) {
  set.seed(seed); X <- cbind(1, matrix(rnorm(n * (p - 1)), n)); if (collinear) X[, p] <- X[, 2] + rnorm(n, sd = 1e-3)
  mu <- exp(pmin(drop(X %*% c(intercept, rnorm(p - 1, sd = coef_sd))), 12)); y <- MASS::rnegbin(n, mu = mu, theta = theta)
  if (outliers > 0) { i <- sample.int(n, outliers); y[i] <- y[i] + rnbinom(outliers, size = theta, mu = 50 * max(mu)) }
  list(x = X, y = y, link = "log") })
scenarios <- list(baseline = negbin(200, 3, 1, 0.5), wide_mu = negbin(200, 9, 1, 1.4, 4), extreme_mu = negbin(200, 12, 1, 1.6, 5), tiny_theta = negbin(200, 3, 0.05, 0.6),
  vtiny_theta = negbin(200, 3, 0.01, 0.6), near_poisson = negbin(200, 3, 5000, 0.5), small_n = negbin(40, 5, 1, 0.7), high_dim = negbin(120, 60, 2, 0.5),
  collinear = negbin(200, 6, 1, 0.6, collinear = TRUE), outliers = negbin(200, 4, 1, 0.5, outliers = 5), big_intercept = negbin(200, 4, 0.5, 1.2, 6), many_zeros = negbin(200, 4, 0.3, 0.6, -0.5))
invisible(study(settings, 61000000L, "results_settings.csv")); invisible(study(scenarios, 62000000L, "results_negbin.csv"))
writeLines(c(R.version.string, vapply(c("fastglm", "MASS", "glm2", "pscl", "ordinal", "logbin", "CVXR"), function(p) paste(p, packageVersion(p)), "")), "versions.txt")
