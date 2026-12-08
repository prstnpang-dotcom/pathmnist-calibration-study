args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 5L) {
  stop(paste(
    "Usage: Rscript recompute_table3.R PREDICTIONS.csv[.gz] SPLITS.csv[.gz]",
    "PAPER_TABLE3.csv OUTPUT_DIR EXPECTED_N_PER_ROLE"
  ), call. = FALSE)
}

read_table <- function(path, required) {
  data <- read.csv(path, colClasses = "character", check.names = FALSE)
  if (!nrow(data) || anyDuplicated(names(data)) || !all(required %in% names(data))) {
    stop(sprintf("Empty or invalid file %s. Required columns: %s", path,
                 paste(required, collapse = ", ")), call. = FALSE)
  }
  data
}

integer_field <- function(value, name, min, max) {
  value <- suppressWarnings(as.numeric(value))
  if (any(!is.finite(value)) || any(value != trunc(value)) || any(value < min | value > max)) {
    stop(sprintf("%s must contain integers in [%d, %d]", name, min, max), call. = FALSE)
  }
  as.integer(value)
}

require_check <- function(condition, message) {
  if (!isTRUE(condition)) stop(message, call. = FALSE)
}

expected_n <- integer_field(args[[5L]], "expected sample count per role", 1, 17184)
expected_methods <- c("cp", "fedcp", "gcfcp_delta_25", "gcfcp_delta_250", "gcfcp_delta_2500")
paper <- read_table(args[[3L]], c("method", "group", "metric", "paper_mean", "paper_se"))
windows <- list(Marginal = 0:8, G1 = 0:2, G2 = 1:3, G3 = 2:4, G4 = 3:5, G5 = 4:8)
popcount <- vapply(0:511, function(mask) sum(as.integer(intToBits(mask)[seq_len(9L)])), integer(1L))

validate_seed <- function(pred, splits) {
  for (name in c("seed", "true_label", "pred_label", "set_mask")) {
    limit <- switch(name, seed = .Machine$integer.max, set_mask = 511L, 8L)
    pred[[name]] <- integer_field(pred[[name]], paste("predictions", name), 0, limit)
  }
  splits$seed <- integer_field(splits$seed, "split seeds", 0, .Machine$integer.max)
  splits$true_label <- integer_field(splits$true_label, "split labels", 0, 8)
  seed <- pred$seed[[1L]]
  require_check(all(pred$seed == seed & pred$method %in% expected_methods), "Unexpected seed/method ID in predictions")
  require_check(all(splits$seed == seed), "Prediction and split seeds differ")
  require_check(all(!is.na(pred$test_id) & nzchar(pred$test_id)), "Missing prediction test ID")
  require_check(all(!is.na(splits$record_id) & nzchar(splits$record_id)), "Missing split record ID")
  require_check(all(splits$role %in% c("calibration", "test")), "Unexpected role in split manifest")
  require_check(all(splits$source_cohort %in% c("val", "test")), "Unexpected source cohort in split manifest")
  require_check(!anyDuplicated(pred[c("method", "test_id")]), "Duplicate prediction key")
  require_check(!anyDuplicated(splits$record_id), "Duplicated ID or overlapping calibration/test within a seed")

  cal_splits <- splits[splits$role == "calibration", , drop = FALSE]
  test_splits <- splits[splits$role == "test", , drop = FALSE]
  require_check(nrow(cal_splits) == expected_n && nrow(test_splits) == expected_n,
                sprintf("Wrong test or calibration count for seed %d", seed))
  cal_client <- integer_field(cal_splits$client_id, "calibration client IDs", 0, 4)
  require_check(all(cal_client == cal_splits$true_label %/% 2L), "Calibration client does not match two-label windows")
  require_check(all(is.na(test_splits$client_id) | !nzchar(test_splits$client_id)), "Test row has a calibration client ID")
  cohort_counts <- as.data.frame(table(splits$role, splits$source_cohort), stringsAsFactors = FALSE)
  names(cohort_counts) <- c("role", "source_cohort", "n")
  cohort_counts$seed <- seed
  if (expected_n == 8592L) {
    require_check(sum(splits$source_cohort == "val") == 10004L && sum(splits$source_cohort == "test") == 7180L,
                  sprintf("Unexpected complete pooled cohort counts for seed %d", seed))
  }

  pred$covered <- bitwAnd(pred$set_mask, bitwShiftL(1L, pred$true_label)) != 0L
  pred$set_size <- popcount[pred$set_mask + 1L]
  threshold_columns <- c("score_true", "threshold")
  if (any(threshold_columns %in% names(pred))) {
    require_check(all(threshold_columns %in% names(pred)), "Missing score_true or threshold")
    score <- as.numeric(pred$score_true)
    tau <- as.numeric(pred$threshold)
    require_check(all(is.finite(score)) && all(!is.na(tau)), "Invalid score or threshold in predictions")
    require_check(identical(pred$covered, score <= tau + 1e-12), "Set membership differs from the score/threshold rule")
  }
  for (group in intersect(names(windows)[-1L], names(pred))) {
    exported <- integer_field(pred[[group]], group, 0, 1)
    require_check(identical(exported == 1L, pred$pred_label %in% windows[[group]]),
                  sprintf("Logged membership for %s does not match the predicted label window", group))
  }

  method_data <- split(pred, pred$method)
  require_check(setequal(names(method_data), expected_methods), "Missing author method in this trial")
  pred_labels <- NULL
  metrics <- do.call(rbind, lapply(method_data, function(rows) {
    order_in_manifest <- match(test_splits$record_id, rows$test_id)
    require_check(nrow(rows) == nrow(test_splits) && !anyNA(order_in_manifest),
                  sprintf("Unaligned test IDs for seed %d and method %s", seed, rows$method[[1L]]))
    rows <- rows[order_in_manifest, , drop = FALSE]
    require_check(identical(rows$true_label, test_splits$true_label),
                  sprintf("Prediction labels differ from manifest for seed %d", seed))
    if (is.null(pred_labels)) pred_labels <<- rows$pred_label
    require_check(identical(rows$pred_label, pred_labels),
                  sprintf("Predicted class changed between methods for seed %d", seed))
    do.call(rbind, lapply(names(windows), function(group) {
      keep <- rows$pred_label %in% windows[[group]]
      n <- sum(keep)
      data.frame(seed = seed, method = rows$method[[1L]], group = group,
                 n = n, n_covered = sum(rows$covered[keep]),
                 coverage = if (n) mean(rows$covered[keep]) else NA_real_,
                 set_size = if (n) mean(rows$set_size[keep]) else NA_real_,
                 empty_set_fraction = if (n) mean(rows$set_size[keep] == 0L) else NA_real_)
    }))
  }))
  list(seed = seed, metrics = metrics, counts = cohort_counts)
}

file_header <- function(connection, required) {
  header <- readLines(connection, n = 1L)
  require_check(length(header) == 1L, "Missing CSV header")
  fields <- names(read.csv(text = header, nrows = 0L, check.names = FALSE))
  require_check(!anyDuplicated(fields) && all(required %in% fields), "Bad CSV header fields")
  fields
}

read_verified_trials <- function(pred_file, split_file) {
  predictions <- gzfile(pred_file, "rt")
  on.exit(close(predictions), add = TRUE)
  manifest <- gzfile(split_file, "rt")
  on.exit(close(manifest), add = TRUE)
  pred_columns <- file_header(predictions, c("seed", "method", "test_id", "true_label", "pred_label", "set_mask"))
  split_columns <- file_header(manifest, c("seed", "role", "record_id", "true_label", "source_cohort", "client_id"))
  pred_n <- expected_n * length(expected_methods)
  split_n <- expected_n * 2L
  trials <- list()
  repeat {
    pred_lines <- readLines(predictions, n = pred_n)
    split_lines <- readLines(manifest, n = split_n)
    if (!length(pred_lines) && !length(split_lines)) break
    require_check(length(pred_lines) == pred_n && length(split_lines) == split_n,
                  "File ends before a complete author trial")
    pred <- read.csv(text = pred_lines, col.names = pred_columns, header = FALSE, colClasses = "character")
    splits <- read.csv(text = split_lines, col.names = split_columns, header = FALSE, colClasses = "character")
    trial <- validate_seed(pred, splits)
    key <- as.character(trial$seed)
    require_check(is.null(trials[[key]]), sprintf("Repeated trial seed %s", key))
    trials[[key]] <- trial
  }
  require_check(length(trials) > 0L, "No author trials found")
  trials
}

trials <- read_verified_trials(args[[1L]], args[[2L]])
seed_metrics <- do.call(rbind, lapply(trials, `[[`, "metrics"))
cohort_counts <- do.call(rbind, lapply(trials, `[[`, "counts"))
row.names(seed_metrics) <- NULL

standard_error <- function(x) {
  x <- x[!is.na(x)]
  if (length(x) > 1L) sd(x) / sqrt(length(x)) else NA_real_
}
mean_observed <- function(x) if (any(!is.na(x))) mean(x, na.rm = TRUE) else NA_real_
method_groups <- split(seed_metrics, list(seed_metrics$method, seed_metrics$group), drop = TRUE)
summary <- do.call(rbind, lapply(method_groups, function(rows) {
  do.call(rbind, lapply(c("coverage", "set_size"), function(metric) {
    data.frame(method = rows$method[[1L]], group = rows$group[[1L]], metric = metric,
               run_seeds = sum(!is.na(rows[[metric]])), run_mean = mean_observed(rows[[metric]]),
               run_se = standard_error(rows[[metric]]), min_n = min(rows$n), max_n = max(rows$n))
  }))
}))

paper$paper_mean <- as.numeric(paper$paper_mean)
paper$paper_se <- as.numeric(paper$paper_se)
require_check(nrow(paper) == 55L && !anyDuplicated(paper[c("method", "group", "metric")]),
              "Paper reference must contain 55 unique Table 3 cells")
comparison <- merge(paper, summary, by = c("method", "group", "metric"), all.x = TRUE, sort = FALSE)
comparison$paper_se_status <- ifelse(is.na(comparison$paper_se), "omitted_less_than_0.01", "reported")
comparison$delta_run_minus_paper <- comparison$run_mean - comparison$paper_mean
digits <- ifelse(comparison$metric == "coverage", 3L, 2L)
comparison$printed_precision_match <- ifelse(is.na(comparison$run_mean), NA,
  sprintf("%.*f", digits, comparison$run_mean) == sprintf("%.*f", digits, comparison$paper_mean))
minimum <- ifelse(comparison$metric == "coverage", .005, .05)
lower_se <- ifelse(is.na(comparison$paper_se), 0, comparison$paper_se)
upper_se <- ifelse(is.na(comparison$paper_se), .01, comparison$paper_se)
comparison$tolerance_lower <- pmax(minimum, 2 * sqrt(lower_se^2 + comparison$run_se^2))
comparison$tolerance_upper <- pmax(minimum, 2 * sqrt(upper_se^2 + comparison$run_se^2))
abs_diff <- abs(comparison$delta_run_minus_paper)
comparison$result <- ifelse(is.na(abs_diff), "not_run", ifelse(is.na(comparison$run_se),
  "insufficient_seeds", ifelse(abs_diff <= comparison$tolerance_lower + 1e-12, "within_tolerance",
  ifelse(abs_diff > comparison$tolerance_upper + 1e-12, "outside_tolerance", "paper_se_omitted_boundary"))))

mean_coverage <- function(method, groups) {
  rows <- summary[summary$method == method & summary$metric == "coverage", , drop = FALSE]
  rows$run_mean[match(groups, rows$group)]
}
groups <- names(windows)[-1L]
fedcp_marginal <- mean_coverage("fedcp", "Marginal")
fedcp_groups <- mean_coverage("fedcp", groups)
delta25_groups <- mean_coverage("gcfcp_delta_25", groups)
delta250_groups <- mean_coverage("gcfcp_delta_250", groups)
delta2500_g3 <- mean_coverage("gcfcp_delta_2500", "G3")
qualitative <- data.frame(
  pattern = c("fedcp_marginal_at_least_90_with_group_below_90",
              "worst_group_delta25_below_delta250", "g3_delta2500_above_fedcp"),
  satisfied = c(fedcp_marginal >= .90 && any(fedcp_groups < .90),
                min(delta25_groups) < min(delta250_groups),
                delta2500_g3 > mean_coverage("fedcp", "G3"))
)

stopifnot(dir.exists(args[[4L]]) || dir.create(args[[4L]], recursive = TRUE))
write.csv(seed_metrics, file.path(args[[4L]], "recomputed_by_seed.csv"), row.names = FALSE)
write.csv(summary, file.path(args[[4L]], "recomputed_summary.csv"), row.names = FALSE)
write.csv(comparison, file.path(args[[4L]], "table3_comparison.csv"), row.names = FALSE)
write.csv(cohort_counts, file.path(args[[4L]], "split_cohort_counts.csv"), row.names = FALSE)
write.csv(qualitative, file.path(args[[4L]], "qualitative_patterns.csv"), row.names = FALSE)
cat(sprintf("Validated %d test rows over %d seeds and %d methods.\n",
            expected_n * length(trials) * length(expected_methods), length(trials), length(expected_methods)))
print(table(comparison$result))
