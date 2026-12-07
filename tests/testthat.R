library(testthat)
library(fastglm)

# The full suite takes several minutes on CRAN's check machines, so on CRAN
# (where NOT_CRAN is not "true") only the core files below run: fitting and
# convergence, the families, sparse, big.matrix and streamed data, the count,
# ordinal and multinomial models, bias reduction, and covariances.
# devtools::check(), rcmdcheck, and R-hub set NOT_CRAN = "true" and run every
# file.
cran_core <- c(
    "convergence-safeguards", "boundary-step", "review-fixes-0.1.5",
    "families-numerical", "families-quasi", "families-native",
    "families-tweedie", "families-nb", "gamma-initialization",
    "cholesky-fallback", "integer-designs", "offset-storage",
    "sparse", "bigmatrix-streaming", "streaming-qr",
    "vcov", "robust-se", "binomial-summary",
    "glmnb", "count-kernels", "zi", "hurdle",
    "ordinal-core", "ordinal-api", "multinom-methods", "multinom-solver",
    "firth"
)

if (identical(Sys.getenv("NOT_CRAN"), "true")) {
    test_check("fastglm")
} else {
    test_check("fastglm", filter = paste0("^(", paste(cran_core, collapse = "|"), ")$"))
}
