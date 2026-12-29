# Counts for each setting and function, as used by the vignette "Convergence and numerical stability".
#   Rscript summarize.R
# Reads the results of study.R in the current folder and writes the two data files of the vignette. A fit is accurate if its log
# likelihood is at most 0.1 below the best value for the same data. `limit` counts fits of fastglm at the limit of the valid values of the mean
# or the dispersion, and `median.gap` is the median distance from the best log likelihood among the fits that are not accurate and have a finite one.
summarize <- function(input, output) {
  r <- read.csv(input); key <- interaction(r$setting, r$method, drop = TRUE, lex.order = TRUE)
  r$gap <- r$best - r$loglik; r$accurate <- !r$error & r$gap <= 0.1
  s <- do.call(rbind, lapply(split(r, factor(key, unique(key))), function(d) {
    fit <- !d$error; poor <- fit & !d$accurate
    data.frame(setting = d$setting[1], method = d$method[1], accurate = sum(d$accurate & !d$warned), accurate.warning = sum(d$accurate & d$warned),
               inaccurate.warning = sum(poor & d$warned), inaccurate = sum(poor & !d$warned), error = sum(d$error), converged = sum(d$converged[fit]),
               limit = sum(d$reason %in% c("converged_boundary", "theta_infinite", "theta_boundary")), iteration.limit = sum(d$reason %in% "iteration_limit"),
               median.gap = if (any(poor & is.finite(d$gap))) signif(median(d$gap[poor & is.finite(d$gap)]), 3) else NA)
  }))
  write.csv(s, output, row.names = FALSE)
}
summarize("results_settings.csv", "../../vignettes/stability-results.csv")
summarize("results_negbin.csv", "../../vignettes/stability-negbin.csv")
