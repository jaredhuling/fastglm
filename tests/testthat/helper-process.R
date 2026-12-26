# Runs R code in a new R process with this session's library path and returns
# its output. env is a named vector of further environment variables. They are
# set in this session while the process runs, because the env argument of
# system2() does not work for Rscript on Windows.
run_fresh_r <- function(code, env = character(), stderr = FALSE) {
    script <- tempfile(fileext = ".R")
    on.exit(unlink(script), add = TRUE)
    writeLines(code, script)
    env <- c(env, R_LIBS = paste(.libPaths(), collapse = .Platform$path.sep))
    old <- Sys.getenv(names(env), unset = NA, names = TRUE)
    on.exit({
        Sys.unsetenv(names(old)[is.na(old)])
        if (any(!is.na(old))) do.call(Sys.setenv, as.list(old[!is.na(old)]))
    }, add = TRUE)
    do.call(Sys.setenv, as.list(env))
    suppressWarnings(system2(file.path(R.home("bin"), "Rscript"), c("--vanilla", shQuote(script)),
                             stdout = TRUE, stderr = stderr))
}
