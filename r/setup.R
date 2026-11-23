# Source this file from the r/ project directory before using analysis helpers.
# All input/output roots can be set before sourcing, through environment variables.
.cops_setup_file <- tryCatch(sys.frame(1)$ofile, error = function(e) NULL)
cops_r_root <- normalizePath(
  if (is.null(.cops_setup_file)) getwd() else dirname(.cops_setup_file),
  winslash = "/", mustWork = TRUE
)

.cops_configured_root <- function(variable, default) {
  root <- Sys.getenv(variable, unset = "")
  if (!nzchar(root)) root <- default
  normalizePath(path.expand(root), winslash = "/", mustWork = FALSE)
}

cops_r_data_root <- .cops_configured_root(
  "COPS_R_DATA_ROOT", file.path(cops_r_root, "data")
)
cops_r_results_root <- .cops_configured_root(
  "COPS_R_RESULTS_ROOT", file.path(cops_r_root, "results")
)

cops_data_path <- function(...) file.path(cops_r_data_root, ...)

cops_results_path <- function(...) {
  path <- file.path(cops_r_results_root, ...)
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  path
}

# This is the HMM output directory containing tidSM/ and tidSM3/.
# Requiring an explicit root prevents silently reading an unrelated model run.
cops_model_output_root <- function() {
  root <- Sys.getenv("COPS_MODEL_OUTPUT_ROOT", unset = "")
  if (!nzchar(root)) {
    stop(paste(
      "Set COPS_MODEL_OUTPUT_ROOT to the HMM output directory containing",
      "tidSM/ and tidSM3/ before running model-output analyses."
    ), call. = FALSE)
  }
  root <- normalizePath(path.expand(root), winslash = "/", mustWork = FALSE)
  if (!dir.exists(root)) {
    stop(paste("COPS_MODEL_OUTPUT_ROOT does not exist:", root), call. = FALSE)
  }
  root
}

rm(.cops_setup_file)
