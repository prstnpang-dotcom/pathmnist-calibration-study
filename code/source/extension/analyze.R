# Analysis of the frozen A/B run. Uses base R for Windows reproducibility.
argv <- commandArgs(trailingOnly = TRUE)
if (length(argv) != 2L) stop("Usage: Rscript analyze.R <completed run> <new report directory>")
raw_dir <- argv[1]
output <- argv[2]
if (!file.exists(file.path(raw_dir, "run_completed.json"))) stop("A and B are not both complete")
if (dir.exists(output)) stop("Choose a fresh report directory")
dir.create(output, recursive = TRUE)

group_classes <- list(0:2, 1:3, 2:4, 3:5, 4:8)
group_names <- c("Overall", paste0("G", 1:5))
metric_names <- c(paste0("coverage_", group_names), paste0("size_", group_names),
                  paste0("empty_", group_names), "worst_coverage", "worst_shortfall")
mask_sizes <- vapply(0:511, function(x) sum(as.integer(intToBits(x))[1:9]), integer(1))
get_groups <- function(pred) cbind(TRUE, vapply(group_classes, function(g) pred %in% g, logical(length(pred))))

read_results <- function(name) {
  rows <- read.csv(gzfile(file.path(raw_dir, name)), stringsAsFactors = FALSE, check.names = FALSE)
  stopifnot(!anyNA(rows$set_mask), all(rows$set_mask %in% 0:511),
            all(rows$true_label %in% 0:8), all(rows$pred_label %in% 0:8))
  rows$covered <- bitwAnd(rows$set_mask, bitwShiftL(1L, rows$true_label)) != 0L
  rows$size <- mask_sizes[rows$set_mask + 1L]
  rows$empty <- rows$size == 0L
  rows
}

values <- function(rows) unname(as.matrix(rows[, c("covered", "size", "empty")]))
metric_values <- function(groups, vals, indices = seq_len(nrow(groups)), weights = NULL) {
  g <- groups[indices, , drop = FALSE]
  v <- vals[indices, , drop = FALSE]
  n <- colSums(g)
  if (!is.null(weights)) {
    g <- g * weights[indices]
    n <- colSums(g)
  }
  denom <- n
  denom[denom == 0] <- NA_real_
  means <- crossprod(g, v) / denom
  worst <- min(means[2:6, 1])
  c(as.vector(means), worst, max(0, 0.9 - worst))
}

metric_ci <- function(matrix_draws, col) {
  x <- matrix_draws[, col]
  acceptable <- mean(is.finite(x))
  interval <- if (acceptable >= 0.95) unname(quantile(x, c(.025, .975), na.rm = TRUE)) else c(NA, NA)
  c(lower_95 = interval[1], upper_95 = interval[2], valid_draw_fraction = acceptable)
}

bootstrap <- function(n, stat) {
  t(vapply(seq_len(2000), function(i) stat(sample.int(n, n, replace = TRUE)),
           numeric(length(metric_names))))
}

as_summary <- function(groups, estimate, boot) {
  n <- colSums(groups)
  data.frame(
    group = group_names, n = n, sparse = n < 100L,
    coverage = estimate[1:6], set_size = estimate[7:12], empty_fraction = estimate[13:18],
    coverage_lower = vapply(1:6, function(i) metric_ci(boot, i)[1], numeric(1)),
    coverage_upper = vapply(1:6, function(i) metric_ci(boot, i)[2], numeric(1))
  )
}

contrast_table <- function(point, draws) {
  data.frame(metric = metric_names, estimate = point,
             t(vapply(seq_along(metric_names), function(i) metric_ci(draws, i), numeric(3))))
}

worst_summary <- function(point, draws) {
  subset(contrast_table(point, draws), metric %in% c("worst_coverage", "worst_shortfall"))
}

a <- read_results("predictions_a.csv.gz")
set.seed(271105)
cohorts <- c("source", "external")
a_methods <- c("FedCP", "GC-FCP-25", "GC-FCP-250", "GC-FCP-2500")
a_stats <- a_boot <- list()
pair_a <- list()
balanced_a <- a_tables <- a_worst <- list()
for (cohort in cohorts) {
  # The v3 run starts one RNG stream at 271105. Its distinct consecutive
  # blocks describe independently resampled cohorts. Within a cohort each
  # method reuses its block so every patch has identical occupancy.
  if (exists("v3_seed_protocol", inherits = FALSE) && v3_seed_protocol) {
    cohort_rng <- get(".Random.seed", envir = .GlobalEnv)
  }
  reference <- a[a$cohort == cohort & a$method == "FedCP", ]
  stopifnot(!anyDuplicated(reference$record_id))
  groups <- get_groups(reference$pred_label)
  a_stats[[cohort]] <- list()
  a_boot[[cohort]] <- list()
  for (method in a_methods) {
    rows <- a[a$cohort == cohort & a$method == method, ]
    stopifnot(identical(rows$record_id, reference$record_id),
              identical(rows$true_label, reference$true_label),
              identical(rows$pred_label, reference$pred_label))
    vals <- values(rows)
    point <- metric_values(groups, vals)
    a_stats[[cohort]][[method]] <- point
    # Restart per cohort so every within-cohort method uses the same bootstrap indices.
    if (exists("v3_seed_protocol", inherits = FALSE) && v3_seed_protocol) {
      assign(".Random.seed", cohort_rng, envir = .GlobalEnv)
    } else {
      set.seed(271105 + match(cohort, cohorts) - 1L)
    }
    boot <- bootstrap(nrow(rows), function(idx) metric_values(groups, vals, idx))
    a_boot[[cohort]][[method]] <- boot
    a_tables[[length(a_tables) + 1L]] <- cbind(cohort = cohort, method = method,
                                               as_summary(groups, point, boot))
    a_worst[[length(a_worst) + 1L]] <- cbind(cohort, method, worst_summary(point, boot))
    client <- (reference$true_label %/% 2L) + 1L
    counts <- tabulate(client, nbins = 5)
    balanced <- if (all(counts > 0)) {
      metric_values(groups, vals, weights = 1 / (5 * counts[client]))
    } else {
      rep(NA_real_, length(metric_names))
    }
    balanced_a[[length(balanced_a) + 1L]] <- data.frame(
      cohort, method, metric = metric_names, weighted_estimate = balanced
    )
  }
  pair_a[[cohort]] <- cbind(
    cohort = cohort, contrast = "GC-FCP-250 minus FedCP",
    contrast_table(a_stats[[cohort]][["GC-FCP-250"]] - a_stats[[cohort]][["FedCP"]],
                   a_boot[[cohort]][["GC-FCP-250"]] - a_boot[[cohort]][["FedCP"]])
  )
}
a_summary <- do.call(rbind, a_tables)
a_shift <- do.call(rbind, lapply(a_methods, function(method) {
  cbind(method, contrast = "external minus source",
        contrast_table(a_stats$external[[method]] - a_stats$source[[method]],
                       a_boot$external[[method]] - a_boot$source[[method]]))
}))
write.csv(a_summary, file.path(output, "a_coverage.csv"), row.names = FALSE)
write.csv(do.call(rbind, a_worst), file.path(output, "a_worst_group.csv"), row.names = FALSE)
write.csv(do.call(rbind, pair_a), file.path(output, "a_paired_methods.csv"), row.names = FALSE)
write.csv(a_shift, file.path(output, "a_shift.csv"), row.names = FALSE)
write.csv(do.call(rbind, balanced_a), file.path(output, "a_equal_client_diagnostic.csv"), row.names = FALSE)
rm(a, a_boot)

b <- read_results("predictions_b.csv.gz")
reference <- b[b$method == "source_direct", ]
stopifnot(!anyDuplicated(reference$record_id), nrow(reference) == 5744L,
          all(reference$budget == 0L), nrow(b) == nrow(reference) * (1L + 30L * 4L * 2L))
groups <- get_groups(reference$pred_label)
b_direct <- metric_values(groups, values(reference))
b_methods <- c("local_split_cp", "source_plus_correction")
budget_values <- c(32, 64, 128, 256)
b_repeat <- b_summary <- b_contrasts <- b_worst <- list()
for (budget in budget_values) {
  average_values <- list()
  for (method in b_methods) {
    matched <- b[b$budget == budget & b$method == method, ]
    splits <- split(seq_len(nrow(matched)), matched[["repeat"]])
    stopifnot(identical(as.integer(names(splits)), 0:29))
    value_sum <- matrix(0, nrow(reference), 3)
    for (repeat_ix in seq_along(splits)) {
      rows <- matched[splits[[repeat_ix]], ]
      stopifnot(identical(rows$record_id, reference$record_id),
                identical(rows$true_label, reference$true_label),
                identical(rows$pred_label, reference$pred_label))
      vals <- values(rows)
      point <- metric_values(groups, vals)
      b_repeat[[length(b_repeat) + 1L]] <- data.frame(
        budget, method, repeat_index = repeat_ix - 1L, metric = metric_names, estimate = point
      )
      value_sum <- value_sum + vals
    }
    average_values[[method]] <- value_sum / 30
  }
  points <- lapply(average_values, function(v) metric_values(groups, v))
  set.seed(271105)
  shared_draws <- replicate(2000, sample.int(nrow(reference), replace = TRUE), simplify = FALSE)
  draws <- lapply(average_values, function(v) {
    t(vapply(shared_draws, function(idx) metric_values(groups, v, idx), numeric(length(metric_names))))
  })
  if (budget == 32L) {
    direct_values <- values(reference)
    direct_draws <- t(vapply(shared_draws, function(idx) metric_values(groups, direct_values, idx),
                              numeric(length(metric_names))))
    b_summary[[1]] <- cbind(budget = 0L, method = "source_direct", as_summary(groups, b_direct, direct_draws))
    b_worst[[1]] <- cbind(budget = 0L, method = "source_direct", worst_summary(b_direct, direct_draws))
  }
  for (method in b_methods) {
    b_summary[[length(b_summary) + 1L]] <- cbind(
      budget, method, as_summary(groups, points[[method]], draws[[method]])
    )
    b_worst[[length(b_worst) + 1L]] <- cbind(budget, method, worst_summary(points[[method]], draws[[method]]))
  }
  b_contrasts[[length(b_contrasts) + 1L]] <- cbind(
    budget, contrast = "source plus correction minus local split CP",
    contrast_table(points[[2]] - points[[1]], draws[[2]] - draws[[1]])
  )
}
b_index <- do.call(rbind, b_summary)
b_difference <- do.call(rbind, b_contrasts)
write.csv(b_index, file.path(output, "b_coverage.csv"), row.names = FALSE)
write.csv(do.call(rbind, b_worst), file.path(output, "b_worst_group.csv"), row.names = FALSE)
write.csv(do.call(rbind, b_repeat), file.path(output, "b_by_repeat.csv"), row.names = FALSE)
write.csv(b_difference, file.path(output, "b_paired_difference.csv"), row.names = FALSE)
primary <- b_index$budget == 128L & b_index$method == "source_plus_correction" & b_index$group == "Overall"
coverage <- b_difference[b_difference$budget == 128L & b_difference$metric == "coverage_Overall", ]
sizes <- b_difference[b_difference$budget == 128L & b_difference$metric == "size_Overall", ]
criteria <- c(
  empirical_coverage_at_least_90pct = b_index$coverage[primary] >= .90,
  paired_coverage_lower_above_minus_1pp = coverage$lower_95 > -.01,
  size_reduction_at_least_003 = sizes$estimate <= -.03,
  paired_size_interval_below_zero = sizes$upper_95 < 0
)
write.csv(data.frame(criterion = names(criteria), met = criteria),
          file.path(output, "b_predeclared_criteria.csv"), row.names = FALSE)

# Both A cohorts use the same y limits and legend to make coverage drops visible.
png(file.path(output, "external_group_coverage.png"), width = 1600, height = 700, res = 150)
par(mfrow = c(1, 2), mar = c(4, 4, 3, 1), oma = c(0, 0, 1, 0))
show_methods <- c("FedCP", "GC-FCP-250")
show_values <- a_summary[a_summary$method %in% show_methods, ]
yl <- range(c(.90, show_values$coverage_lower, show_values$coverage_upper), na.rm = TRUE)
colors <- c("#2F6074", "#B54E36")
for (cohort in cohorts) {
  plot(1:6, rep(.9, 6), type = "n", xaxt = "n", xlab = "Predefined group",
       ylab = "Coverage", ylim = yl, main = if (cohort == "source") "Source holdout" else "External cohort")
  axis(1, at = 1:6, labels = group_names)
  abline(h = .9, col = "grey50", lty = 2)
  for (ix in seq_along(show_methods)) {
    result <- show_values[show_values$cohort == cohort & show_values$method == show_methods[ix], ]
    x <- 1:6 + c(-.13, .13)[ix]
    points(x, result$coverage, pch = 16, col = colors[ix])
    arrows(x, result$coverage_lower, x, result$coverage_upper, angle = 90, code = 3,
           length = .04, col = colors[ix])
  }
  legend("bottomleft", show_methods, col = colors, pch = 16, bty = "n", cex = .78)
}
dev.off()

png(file.path(output, "target_budget_tradeoff.png"), width = 1600, height = 700, res = 150)
par(mfrow = c(1, 2), mar = c(4, 4, 3, 1))
main <- b_index[b_index$group == "Overall", ]
for (measure in c("coverage", "set_size")) {
  ylab <- if (measure == "coverage") "Coverage" else "Mean labels per set"
  plot(seq_along(budget_values), main[main$method == b_methods[1], measure],
       type = "n", xaxt = "n", xlab = "Target labels", ylab = ylab,
       ylim = range(c(main[[measure]], if (measure == "coverage") .90 else NULL)),
       main = if (measure == "coverage") "Target coverage" else "Prediction-set size")
  axis(1, at = seq_along(budget_values), labels = budget_values)
  if (measure == "coverage") abline(h = .9, lty = 3, col = "grey45")
  abline(h = main[main$method == "source_direct", measure], lty = 2, col = "grey40")
  for (ix in seq_along(b_methods)) {
    lines(seq_along(budget_values), main[main$method == b_methods[ix], measure],
          type = "b", col = colors[ix], pch = 16)
  }
  legend("bottomright", c("Local split CP", "Source + correction", "Source only"),
         col = c(colors, "grey40"), lty = c(1, 1, 2), bty = "n", cex = .76)
}
dev.off()
writeLines(capture.output(sessionInfo()), file.path(output, "r_session.txt"))

