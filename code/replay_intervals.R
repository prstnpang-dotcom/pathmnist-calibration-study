# Run from the code directory: Rscript --vanilla replay_intervals.R ../verification/r-replay
# Uses the retained analysis functions and their original random seeds.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("Provide a fresh output directory")
out <- args[1]
if (dir.exists(out)) stop("Output directory already exists")
source("source/extension/analyze_v3.R")
dir.create(out, recursive = TRUE)
v3_c_tables("data/main", out, draws = 10000L)

compare_table <- function(name) {
  actual <- read.csv(file.path(out, name), check.names = FALSE)
  expected <- read.csv(file.path("results/main", name), check.names = FALSE)
  verdict <- all.equal(actual, expected, tolerance = 1e-10, check.attributes = FALSE)
  if (!isTRUE(verdict)) stop(name, ": ", paste(verdict, collapse = "; "))
  cat("MATCH", name, "\n")
}
for (name in c("c_effects.csv", "c_budget_summary.csv", "c_predeclared_criteria.csv",
               "c_bootstrap_draws.csv", "c_band_diagnostics.csv")) compare_table(name)

v3_simulation("data/simulation/s_predictions.csv.gz", out)
for (name in c("s_mechanism_contrasts.csv")) compare_table(name)
writeLines(capture.output(sessionInfo()), file.path(out, "session.txt"))
cat("PASS: original paired patch bootstrap and simulation summaries reproduced.\n")
