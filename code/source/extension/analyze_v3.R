# Source in RStudio from the locked run directory. No external files are read on source.
v3_budgets <- c(32L, 64L, 128L, 256L)
v3_methods <- c("local_split_cp", "source_plus_correction", "matched_correction",
                "unpenalized", "penalized", "target_only")
v3_groups <- list(G1 = 0:2, G2 = 1:3, G3 = 2:4, G4 = 3:5, G5 = 4:8)
v3_nominal <- .90
v3_sizes <- vapply(0:511, function(k) sum(as.integer(intToBits(k))[1:9]), integer(1))
v3_write <- function(x, out, name) write.csv(x, file.path(out, name), row.names = FALSE, na = "NA")
v3_key <- function(method, budget) paste(method, budget, sep = "/")
v3_enter_rng <- function() {
  kinds <- RNGkind()
  existed <- exists(".Random.seed", envir=.GlobalEnv, inherits=FALSE)
  prior <- if (existed) get(".Random.seed",envir=.GlobalEnv)
  RNGkind("Mersenne-Twister","Inversion","Rejection")
  function() {
    do.call(RNGkind,as.list(kinds))
    if (existed) assign(".Random.seed",prior,envir=.GlobalEnv) else
      if (exists(".Random.seed",envir=.GlobalEnv,inherits=FALSE)) rm(".Random.seed",envir=.GlobalEnv)
  }
}
v3_group_flags <- function(prediction) {
  matrix(vapply(v3_groups, function(g) prediction %in% g, logical(length(prediction))),
         nrow = length(prediction), dimnames = list(NULL, names(v3_groups)))
}
v3_H <- function(rates) pmax(0, v3_nominal - apply(rates, 2L, min))
v3_gap_delta <- function(lhs, rhs, radius) {
  # Inputs are group x draw-of-training-labels. Clip before the nonlinear map.
  lo <- function(x) v3_H(pmin(x + radius, 1))
  hi <- function(x) v3_H(pmax(x - radius, 0))
  c(estimate = mean(v3_H(lhs) - v3_H(rhs)),
    lower_95 = mean(lo(lhs) - hi(rhs)), upper_95 = mean(hi(lhs) - lo(rhs)))
}
v3_valid_interval <- function(x) {
  valid <- is.finite(x)
  if (mean(valid) < .95) return(c(NA_real_, NA_real_))
  unname(quantile(x[valid], c(.025, .975), type = 7))
}
v3_read_masks <- function(run, ref, methods = v3_methods, budgets = v3_budgets, reps = 30L) {
  conn <- gzfile(file.path(run, "c_masks.csv.gz"), "rt")
  on.exit(close(conn))
  header <- strsplit(readLines(conn, n = 1L), ",", fixed = TRUE)[[1]]
  stopifnot(identical(header, c("repeat", "budget", "method", ref$record_id)))
  out <- list()
  for (method in methods) for (budget in budgets) {
    out[[v3_key(method, budget)]] <- matrix(NA_integer_, nrow(ref), reps)
  }
  seen <- matrix(FALSE, length(out), reps, dimnames = list(names(out), NULL))
  repeat {
    rows <- readLines(conn, n = 20L, warn = FALSE)
    if (!length(rows)) break
    for (fields in strsplit(rows, ",", fixed = TRUE)) {
      key <- v3_key(fields[3], fields[2])
      ix <- as.integer(fields[1]) + 1L
      stopifnot(key %in% names(out), ix %in% seq_len(reps), !seen[key,ix],
                length(fields) == 3L + nrow(ref))
      masks <- as.integer(fields[-(1:3)])
      stopifnot(!anyNA(masks), all(masks >= 0L & masks <= 511L))
      out[[key]][,ix] <- masks
      seen[key,ix] <- TRUE
    }
  }
  stopifnot(all(seen))
  out
}
v3_observations <- function(mask, truth) {
  n <- nrow(mask)
  list(hit = matrix(bitwAnd(mask, bitwShiftL(1L, truth)) != 0L, n),
       size = matrix(v3_sizes[mask + 1L], n))
}
v3_patch_summary <- function(x, flags) {
  gn <- colSums(flags)
  denom <- ifelse(gn > 0L, gn, NA_real_)
  rows <- function(y) crossprod(flags, y) / denom
  cover <- rows(x$hit)
  size <- rows(x$size)
  empty <- rows(x$size == 0L)
  full <- rows(x$size == 9L)
  grid <- expand.grid(group = colnames(flags), repeat_index = seq_len(ncol(x$hit)) - 1L,
                      KEEP.OUT.ATTRS = FALSE, stringsAsFactors = FALSE)
  cbind(grid, n = as.vector(gn), sparse = as.vector(gn < 100L), coverage = as.vector(cover),
        set_size = as.vector(size), empty_fraction = as.vector(empty), full_fraction = as.vector(full))
}

# A given predicted class has a single threshold in each method / repeat. Within
# each class the covered subsets are thus nested in true-score order. Recover
# that order from the saved binary masks and check every prefix before using it
# to sum exact bootstrap occupancy counts for all 60 outputs at once.
v3_make_prefix <- function(hit, prediction) {
  stopifnot(nrow(hit) == length(prediction))
  n <- nrow(hit)
  ord <- order(prediction, -rowSums(hit), seq_len(n))
  sizes <- tabulate(prediction + 1L, nbins = 9L)
  starts <- c(0, cumsum(sizes))[1:9]
  ends <- starts + sizes
  covered <- matrix(0L, 9L, ncol(hit))
  for (a in which(sizes > 0L)) {
    block <- hit[ord[(starts[a]+1L):ends[a]],,drop = FALSE]
    covered[a,] <- colSums(block)
    # An ordered binary column with at least one hit may only transition 1 -> 0.
    if (nrow(block) > 1L && any(block[-1L,,drop=FALSE] & !block[-nrow(block),,drop=FALSE])) {
      stop("True-label hit sets are not nested within a predicted class")
    }
  }
  list(ord = ord, starts = starts, ends = ends, indices = covered + starts,
       groups = t(v3_group_flags(0:8)))
}
v3_prefix_rates <- function(weights, map) {
  cum <- c(0, cumsum(weights[map$ord]))
  base <- cum[map$starts + 1L]
  hits <- matrix(cum[map$indices + 1L], nrow = 9L) - base
  n <- as.vector(map$groups %*% (cum[map$ends + 1L] - base))
  (map$groups %*% hits) / ifelse(n > 0L, n, NA_real_)
}
v3_compare <- function(C, B, pred, name, reps = 10000L, seed = 271106L) {
  stopifnot(identical(dim(C$size), dim(B$size)), identical(dim(C$hit), dim(B$hit)),
            length(pred) == nrow(B$hit), ncol(B$hit) == ncol(C$hit))
  nr <- ncol(B$hit)
  n <- length(pred)
  ci <- seq_len(nr)
  bi <- ci + nr
  map <- v3_make_prefix(cbind(C$hit, B$hit), pred)
  observed <- v3_prefix_rates(rep.int(1L,n), map)
  prim <- identical(name, "primary_128")
  point_cov_delta <- rowMeans(C$hit) - rowMeans(B$hit)
  point_size_delta <- rowMeans(C$size) - rowMeans(B$size)
  obs <- data.frame(draw = seq_len(reps), max_abs_dev = NA_real_, coverage = 0, set_size = 0)
  group_diffs <- matrix(NA_real_, reps, 5L)
  witness <- matrix(0L,n,min(reps,2L))
  set.seed(seed)
  for (i in seq_len(reps)) {
    # Each patch occupancy applies to all methods and all label repeats.
    weights <- tabulate(sample.int(n, n, replace = TRUE), nbins = n)
    if (i <= ncol(witness)) witness[,i] <- weights
    rates <- v3_prefix_rates(weights, map)
    if (all(is.finite(rates - observed))) obs$max_abs_dev[i] <- max(abs(rates - observed))
    obs$coverage[i] <- sum(weights * point_cov_delta) / n
    obs$set_size[i] <- sum(weights * point_size_delta) / n
    group_diffs[i,] <- rowMeans(rates[,ci,drop=FALSE] - rates[,bi,drop=FALSE])
  }
  ok <- is.finite(obs$max_abs_dev)
  radius <- if (mean(ok) >= .95) unname(quantile(obs$max_abs_dev[ok], .95, type=7)) else NA_real_
  lhs <- observed[,if (prim) bi else ci,drop=FALSE]
  rhs <- observed[,if (prim) ci else bi,drop=FALSE]
  effect <- function(metric, triple) data.frame(contrast = name, metric,
    estimate = unname(triple[1L]), lower_95 = unname(triple[2L]), upper_95 = unname(triple[3L]))
  rows <- list(effect("gap", v3_gap_delta(lhs, rhs, radius)),
               effect("coverage", c(mean(point_cov_delta), v3_valid_interval(obs$coverage))),
               effect("set_size", c(mean(point_size_delta), v3_valid_interval(obs$set_size))))
  for (g in 1:5) rows[[3L+g]] <- effect(paste0("coverage_G",g), c(
    mean(observed[g,ci] - observed[g,bi]), v3_valid_interval(group_diffs[,g])))
  list(effects = do.call(rbind, rows), diagnostic = data.frame(contrast = name, seed,
       draws = reps, valid_draws = sum(ok), invalid_fraction = mean(!ok), radius,
       original_group_missing = any(!is.finite(observed)), quantile_type = 7L,
       gap_direction = if (prim) "B-C" else "C-B"),
       draws = cbind(contrast=name, obs), witness = witness,
       pair = data.frame(contrast = name, repeat_index = ci - 1L, gap = v3_H(lhs)-v3_H(rhs),
                         coverage = colMeans(C$hit)-colMeans(B$hit),
                         set_size = colMeans(C$size)-colMeans(B$size)))
}

v3_selfcheck <- function(out = "ide/outputs/v3-r-fixture") {
  stopifnot(identical(Sys.getenv("RSTUDIO"), "1"))
  dir.create(out, recursive=TRUE, showWarnings=FALSE)
  B <- matrix(c(.80,1,1,.80), 2)
  C <- matrix(.9, 2, 2)
  near <- function(x, y) isTRUE(all.equal(as.numeric(x), as.numeric(y), tolerance=1e-12))
  stopifnot(near(mean(v3_H(B)), .1), near(v3_H(as.matrix(rowMeans(B))), 0),
            near(v3_gap_delta(B,C,.02), c(.10,.06,.12)),
            near(v3_gap_delta(C,B,.02), c(-.10,-.12,-.06)),
            is.na(v3_H(rbind(B, NA_real_))[1]), near(v3_H(matrix(.97,5,2)),c(0,0)))
  rank <- function(m) ceiling((m+1)*.9)
  stopifnot(identical(rank(c(16,32,64,128,256)), c(16,30,59,117,232)),
            all(is.na(v3_valid_interval(c(rep(1,94),rep(NA,6))))),
            near(v3_valid_interval(c(rep(1,95),rep(NA,5))), c(1,1)))
  pred <- rep(0:8,4L)
  x <- seq_along(pred)
  hit <- outer(x %% 5L, c(1,3,2,4), "<=")
  map <- v3_make_prefix(hit, pred)
  w <- (x %% 4L)
  flags <- v3_group_flags(pred)
  rates <- crossprod(flags,hit*w)/as.vector(crossprod(flags,w))
  stopifnot(near(v3_prefix_rates(w,map), rates))
  run <- function(missing) {
    g <- if (missing) rep(0L,length(x)) else pred
    A <- list(hit=hit[,1:2],size=1L+hit[,1:2]); Z <- list(hit=hit[,3:4],size=1L+hit[,3:4])
    ans <- v3_compare(A,Z,g,"primary_128",reps=30L)
    set.seed(271106L)
    ids <- sample.int(length(x),length(x),replace=TRUE)
    stopifnot(near(ans$draws$coverage[1L], mean(A$hit[ids,]-Z$hit[ids,])),
              near(ans$draws$set_size[1L], mean(A$size[ids,]-Z$size[ids,])))
    if (missing) {
      stopifnot(ans$diagnostic$valid_draws==0L, is.na(ans$effects$estimate[1L]),
                all(is.na(unlist(ans$effects[1L,c("lower_95","upper_95")]))))
    } else {
      raw <- function(y,ix) crossprod(flags[ix,,drop=FALSE],y[ix,,drop=FALSE])/colSums(flags[ix,,drop=FALSE])
      err <- max(abs(raw(hit,ids)-raw(hit,seq_along(x))))
      stopifnot(near(err,ans$draws$max_abs_dev[1L]))
    }
  }
  run(FALSE); run(TRUE)
  # Synthetic masks exercise test-ID checks, repeat order and parser.
  tmp <- tempfile(); dir.create(tmp); on.exit(unlink(tmp, recursive=TRUE))
  writer <- gzfile(file.path(tmp,"c_masks.csv.gz"),"wt")
  writeLines(c("repeat,budget,method,test:3,test:1", "1,32,penalized,3,4", "0,32,penalized,1,2"),writer)
  close(writer)
  tab <- data.frame(record_id=c("test:3","test:1"))
  m <- v3_read_masks(tmp,tab,"penalized",32,2)[[1]]
  stopifnot(identical(as.vector(m),1:4), inherits(try(v3_read_masks(tmp,tab[2:1,,drop=FALSE],"penalized",32,2),silent=TRUE),"try-error"))
  p <- v3_patch_summary(v3_observations(m,c(0L,1L)),cbind(Overall=TRUE,v3_group_flags(c(0L,1L))))
  stopifnot(all(is.na(p$coverage[p$group=="G5"])), near(p$coverage[p$group=="Overall"], c(1,.5)))
  writeLines(c("V3_R_FIXTURE_PASS", paste("RStudio PID",Sys.getpid()), R.version.string,
    paste("UTC",format(Sys.time(),tz="UTC",usetz=TRUE)),
    "Switching worst group: mean repeated gap = 0.10; gap of mean rates = 0.",
    "Primary band [0.06,0.12]; reversed secondary band [-0.12,-0.06].",
    "Same-resample direct matrix reconstruction; 95% valid cutoff; missing group, finite ranks, CSV test-ID order and integer masks verified."),
    file.path(out,"RSTUDIO_V3_FIXTURE.txt"))
  message("V3_R_FIXTURE_PASS")
}

v3_c_tables <- function(run, out, expected_patches = 5744L, draws = 10000L) {
  ref <- read.csv(file.path(run,"c_test.csv"), stringsAsFactors=FALSE, check.names=FALSE)
  stopifnot(nrow(ref)==expected_patches,!anyDuplicated(ref$record_id),!anyNA(ref),
            all(ref$pred_label %in% 0:8), all(ref$true_label %in% 0:8))
  masks <- v3_read_masks(run,ref)
  flags <- cbind(Overall=TRUE,v3_group_flags(ref$pred_label))
  repetitions <- gaps <- summaries <- list()
  cache <- list()
  for (method in v3_methods) for (budget in v3_budgets) {
    key <- v3_key(method,budget)
    x <- v3_observations(masks[[key]],ref$true_label)
    point <- v3_patch_summary(x,flags)
    cov <- matrix(point$coverage,nrow=ncol(flags))[-1L,,drop=FALSE]
    h <- v3_H(cov)
    r_n <- ncol(cov)
    repetitions[[key]] <- cbind(budget,method,point)
    gaps[[key]] <- data.frame(budget,method,repeat_index=seq_len(r_n)-1L,
                              worst_coverage=apply(cov,2,min),gap=h)
    groups <- split(point,factor(point$group,levels=colnames(flags)))
    summaries[[key]] <- do.call(rbind,lapply(groups,function(z) {
      data.frame(budget,method,group=z$group[1L],n=z$n[1L],sparse=z$sparse[1L],
        coverage=mean(z$coverage),set_size=mean(z$set_size),empty_fraction=mean(z$empty_fraction),
        full_fraction=mean(z$full_fraction),mean_repeated_gap=mean(h),
        gap_of_mean_rates=v3_H(as.matrix(rowMeans(cov))),
        count_gap_over_2pp=sum(h>.02+1e-12),freq_gap_over_2pp=mean(h>.02+1e-12))
    }))
    if (key %in% c("penalized/128","source_plus_correction/128","source_plus_correction/256")) cache[[key]] <- x
  }
  pool <- do.call(rbind,summaries)
  v3_write(do.call(rbind,repetitions),out,"c_by_repeat.csv")
  v3_write(do.call(rbind,gaps),out,"c_gap_by_repeat.csv")
  v3_write(pool,out,"c_budget_summary.csv")
  comps <- list(primary_128=128L,secondary_128v256=256L)
  analyses <- lapply(names(comps), function(name) v3_compare(
    cache[["penalized/128"]],cache[[v3_key("source_plus_correction",comps[[name]])]],ref$pred_label,name,
    reps=draws))
  effects <- do.call(rbind,lapply(analyses,"[[","effects"))
  v3_write(effects,out,"c_effects.csv")
  v3_write(do.call(rbind,lapply(analyses,"[[","diagnostic")),out,"c_band_diagnostics.csv")
  v3_write(do.call(rbind,lapply(analyses,"[[","draws")),out,"c_bootstrap_draws.csv")
  witness <- do.call(rbind,lapply(seq_along(analyses),function(j) {
    w <- analyses[[j]]$witness
    data.frame(contrast=names(comps)[j],draw=rep(seq_len(ncol(w)),each=nrow(w)),
               record_id=ref$record_id,weight=as.vector(w))
  }))
  v3_write(witness,out,"c_boot_witness.csv")
  v3_write(do.call(rbind,lapply(analyses,"[[","pair")),out,"c_paired_repeats.csv")
  cnt <- function(name,method,budget) pool[pool$group=="Overall" & pool$method==method & pool$budget==budget,name]
  criterion <- function(contrast,id,x,comparator,limit) {
    pass <- switch(comparator,">"=x>limit,">="=x>=limit,"<="=x<=limit)
    data.frame(contrast,criterion=id,value=x,comparator,limit,met=pass)
  }
  all_rules <- list()
  for (name in names(comps)) {
    e <- effects[effects$contrast==name,]
    at <- function(m,col) e[[col]][e$metric==m]
    rule <- function(id,x,comparison,limit) criterion(name,id,x,comparison,limit)
    rules <- list(rule("C_coverage",cnt("coverage","penalized",128L),">=",.90),
                  rule("C_minus_B_coverage_lower",at("coverage","lower_95"),">",-.01),
                  rule("C_minus_B_size_upper",at("set_size","upper_95"),"<=",.03))
    if (name=="primary_128") {
      rules <- c(rules,list(rule("B_minus_C_gap_point",at("gap","estimate"),">=",.02),
                            rule("B_minus_C_gap_lower",at("gap","lower_95"),">",0)))
    } else {
      rules <- c(rules,list(rule("B_coverage",cnt("coverage","source_plus_correction",256L),">=",.90),
                            rule("C_minus_B_gap_upper",at("gap","upper_95"),"<=",.02)))
    }
    all_rules[[name]] <- do.call(rbind,rules)
  }
  v3_write(do.call(rbind,all_rules),out,"c_predeclared_criteria.csv")
  main <- pool[pool$budget==128,]
  main$unit <- "image patch"
  v3_write(main,out,"table3_target_128.csv")

  ledger <- read.csv(gzfile(file.path(run,"label_ledger.csv.gz")), check.names=FALSE,stringsAsFactors=FALSE)
  if (any(ledger$record_id %in% ref$record_id)) stop("Final test patch appeared in label ledger")
  keys <- unique(ledger[c("budget","method","role")])
  union <- lapply(seq_len(nrow(keys)),function(j) {
    k <- keys[j,]; z <- ledger[ledger$method==k$method & ledger$budget==k$budget & ledger$role==k$role,]
    reps <- table(z[["repeat"]])
    stopifnot(length(reps)==30L)
    data.frame(k,labels_per_repeat_min=min(reps),labels_per_repeat_max=max(reps),
               distinct_labels_over_30=length(unique(z$record_id)))
  })
  unions <- do.call(rbind,union)
  v3_write(unions,out,"label_unions_by_role.csv")
  total <- lapply(seq_len(nrow(unique(ledger[c("method","budget")]))),function(i) {
    k <- unique(ledger[c("method","budget")])[i,]
    z <- ledger[ledger$method==k$method & ledger$budget==k$budget,]
    # Optional reserved/unused IDs document total allocation but are not observed labels.
    none <- tolower(z$role) %in% c("reserved","reserved_unused","unused","unread","reserved_unread","held_unused") |
      grepl("reserved|unused|unread",tolower(z$role))
    used <- z[!none,]
    per_r <- vapply(split(used$record_id,used[["repeat"]]),function(x)length(unique(x)),integer(1))
    stopifnot(length(per_r)==30L)
    expected <- if (k$method=="matched_correction") k$budget/2L else k$budget
    if (any(per_r!=expected)) stop("Mismatch in observed-label ledger for ",k$method," budget ",k$budget)
    data.frame(k,observed_per_repeat=expected,distinct_observed_over_30=length(unique(used$record_id)))
  })
  v3_write(do.call(rbind,total),out,"label_unions_observed.csv")
  fits <- read.csv(file.path(run,"c_atom_fits.csv"),check.names=FALSE, stringsAsFactors=FALSE,
                   colClasses=c(selected_lambda="character"))
  stopifnot(all(c("repeat","budget","method","atom","adapt_n","b","selected_lambda") %in% names(fits)))
  keys <- unique(fits[c("budget","method","atom")])
  atom <- do.call(rbind,lapply(seq_len(nrow(keys)),function(i) {
    k <- keys[i,]; x <- fits[fits$method==k$method & fits$budget==k$budget & fits$atom==k$atom,]
    stopifnot(nrow(x)==30L, !anyDuplicated(x[["repeat"]]), all(x$adapt_n>=0))
    present <- x$adapt_n>0
    zero <- abs(x$b)<=1e-10
    data.frame(k,mean_adapt_n=mean(x$adapt_n),min_adapt_n=min(x$adapt_n),max_adapt_n=max(x$adapt_n),
      absent_n=sum(!present),absent_fraction=mean(!present),zero_given_observed_n=sum(present & zero),
      zero_given_observed_fraction=if(any(present))mean(zero[present]) else NA_real_,
      positive_n=sum(x$b>1e-10),negative_n=sum(x$b< -1e-10),mean_b=mean(x$b),mean_abs_b=mean(abs(x$b)),
      median_b=median(x$b),min_b=min(x$b),max_b=max(x$b))
  }))
  v3_write(atom,out,"c_atom_diagnostics.csv")
  choices <- unique(fits[c("repeat","budget","method","selected_lambda")])
  lambda <- aggregate(rep(1L,nrow(choices)),choices[c("budget","method","selected_lambda")],sum)
  names(lambda)[ncol(lambda)] <- "selected_count"
  lambda$selected_frequency <- lambda$selected_count/30
  v3_write(lambda,out,"c_penalty_selection.csv")
  rank_grid <- expand.grid(budget=v3_budgets,method=v3_methods,stringsAsFactors=FALSE)
  rank_grid$m <- ifelse(rank_grid$method %in% c("local_split_cp","source_plus_correction"),
                        rank_grid$budget,rank_grid$budget/2)
  rank_grid$k <- ceiling((rank_grid$m+1)*.90)
  rank_grid$rank_level <- rank_grid$k/(rank_grid$m+1)
  v3_write(rank_grid,out,"budget_ranks.csv")
  v3_plot_budget(pool,rank_grid,file.path(out,"figure1_budget.png"))
}

v3_plot_budget <- function(pool,ranks,path) {
  png(path,width=2500,height=1570,res=185)
  on.exit(dev.off())
  cols <- c("#2C708E","#B44828","#718096","#9E7944","#087E6D","#7867A7")
  labels <- c("Local split CP","Source + uniform","Uniform, matched calibration",
              "Atom, unpenalized","Source + penalized atom","Target-only penalized atom")
  par(mfrow=c(2,2),mar=c(4,4.6,2.5,1),oma=c(0,0,1,0))
  ds <- pool[pool$group=="Overall",]
  for (v in c("coverage","mean_repeated_gap","set_size")) {
    y <- ds[[v]]*if (v=="set_size") 1 else 100
    lim <- range(c(y,if(v=="coverage")90 else if(v=="mean_repeated_gap")0),finite=TRUE)
    if (!all(is.finite(lim))) lim <- c(0,1)
    header <- switch(v,coverage="Overall patch coverage",mean_repeated_gap="Worst-group shortfall",set_size="Prediction-set size")
    unit <- switch(v,coverage="Covered patches (%)",mean_repeated_gap="Mean per-repeat shortfall (pp)",set_size="Mean classes per patch")
    plot(1:4,rep(mean(lim),4),type="n",xaxt="n",xlab="Total target-label budget",ylab=unit,ylim=lim,main=header)
    axis(1,at=1:4,labels=v3_budgets)
    if (v=="coverage") abline(h=90,col="#888888",lty=2)
    for (j in seq_along(v3_methods)) {
      z <- ds[ds$method==v3_methods[j],]; z <- z[match(v3_budgets,z$budget),]
      lines(1:4,z[[v]]*if(v=="set_size")1 else 100,type="b",col=cols[j],
            pch=c(1,15,2,4,16,5)[j],lty=c(2,1,3,4,1,2)[j],lwd=if(j %in% c(2,5))2 else 1)
    }
  }
  plot.new(); par(usr=c(0,1,0,1))
  legend(.02,1,labels,col=cols,lty=c(2,1,3,4,1,2),pch=c(1,15,2,4,16,5),
         ncol=2,cex=.72,bty="n",xpd=NA)
  text(.02,.62,"Final calibration n / rank k / rank level (%)",adj=0,font=2,cex=.88)
  text(.02,.49,"Budget",adj=0); text(.37,.49,"Full-budget methods",adj=.5);text(.79,.49,"Split / matched",adj=.5)
  for (j in 1:4) {
    y <- .49-j*.095
    text(.02,y,v3_budgets[j],adj=0)
    for (b in 1:2) {
      z <- ranks[ranks$budget==v3_budgets[j] & ranks$method==c("source_plus_correction","penalized")[b],]
      text(c(.37,.79)[b],y,sprintf("%d / %d / %.2f",z$m,z$k,100*z$rank_level),cex=.8)
    }
  }
}

v3_sim_rows <- function(data) {
  by <- c("composition","mechanism","eta","budget","seed")
  stopifnot(!anyDuplicated(data[c(by,"method")]), all(data$method %in% c("uniform","penalized")),
            all(is.finite(as.matrix(data[c("G1","G2","G3","G4","overall_coverage","atom4_coverage")]))))
  data$worst <- do.call(pmin,data[c("G1","G2","G3","G4")])
  data$gap <- pmax(0,.9-data$worst)
  names_keep <- c(by,"overall_coverage","gap","worst","atom4_coverage")
  z <- merge(data[data$method=="uniform",names_keep],data[data$method=="penalized",names_keep],
             by=by,suffixes=c("_B","_C"),all=TRUE,sort=TRUE)
  stopifnot(!anyNA(z),nrow(z)*2L==nrow(data))
  z$gap_improvement <- z$gap_B-z$gap_C
  z
}
v3_sens_summary <- function(z) {
  names_key <- c("composition","mechanism","eta","budget")
  chunks <- split(z,interaction(z[names_key],drop=TRUE,lex.order=TRUE))
  do.call(rbind,lapply(chunks,function(rows) {
    n <- nrow(rows); mcse <- function(v) sd(v)/sqrt(n)
    data.frame(rows[1,names_key],n,gap_B=mean(rows$gap_B),gap_C=mean(rows$gap_C),
      gap_improvement=mean(rows$gap_improvement),mcse=mcse(rows$gap_improvement),
      gap_B_mcse=mcse(rows$gap_B),gap_C_mcse=mcse(rows$gap_C),
      overall_B=mean(rows$overall_coverage_B),overall_C=mean(rows$overall_coverage_C),
      worst_below_80_B=mean(rows$worst_B<.8),worst_below_80_C=mean(rows$worst_C<.8),
      atom4_miscoverage_B=mean(1-rows$atom4_coverage_B),
      atom4_miscoverage_C=mean(1-rows$atom4_coverage_C),
      atom4_shortfall_B=mean(pmax(0,.9-rows$atom4_coverage_B)),
      atom4_shortfall_C=mean(pmax(0,.9-rows$atom4_coverage_C)))
  }))
}
v3_mechanisms <- function(z,strict=TRUE) {
  s <- z[z$budget==128L,]
  common <- s[s$mechanism=="common",c("composition","seed","gap_improvement")]
  rare <- s[s$mechanism %in% c("rare_positive","rare_negative") & abs(s$eta-.08)<1e-10,
            c("composition","seed","gap_improvement","mechanism","eta","budget")]
  pair <- merge(rare,common,by=c("composition","seed"),suffixes=c("_rare","_common"),
                all.x=TRUE,sort=TRUE)
  stopifnot(nrow(pair)==nrow(rare),!anyNA(pair))
  pair$difference <- pair$gap_improvement_rare-pair$gap_improvement_common
  chunks <- split(pair,interaction(pair[c("composition","mechanism")],drop=TRUE))
  summary <- do.call(rbind,lapply(chunks,function(x) {
    if (strict) stopifnot(setequal(x$seed,271300:271599))
    data.frame(x[1,c("composition","mechanism","eta","budget")],n=nrow(x),
               mean_difference=mean(x$difference),mcse=sd(x$difference)/sqrt(nrow(x)))
  }))
  list(seeds=pair,summary=summary)
}
v3_simulation <- function(file,out) {
  data <- read.csv(gzfile(file),stringsAsFactors=FALSE,check.names=FALSE)
  stopifnot(nrow(data)==48000L,setequal(data$seed,271300:271599),setequal(data$budget,v3_budgets),
            setequal(data$composition,c("balanced","imbalanced")),
            setequal(data$mechanism,c("common","rare_positive","rare_negative","multi")))
  z <- v3_sim_rows(data)
  v3_write(z,out,"s_paired_by_seed.csv")
  sens <- v3_sens_summary(z)
  stopifnot(nrow(sens)==80L,all(sens$n==300L))
  v3_write(sens,out,"s_sensitivity.csv")
  mech <- v3_mechanisms(z)
  stopifnot(nrow(mech$summary)==4L)
  v3_write(mech$summary,out,"s_mechanism_contrasts.csv")
  v3_write(mech$seeds,out,"s_mechanism_contrasts_by_seed.csv")
  v3_plot_simulation(sens,file.path(out,"figure2_simulation.png"))
}
v3_plot_simulation <- function(x,path) {
  png(path,width=2600,height=1370,res=180)
  on.exit(dev.off())
  par(mfrow=c(2,4),mar=c(3.6,4.1,2.6,.6),oma=c(2.2,0,.6,.5))
  colors <- c("#1A7468","#A7482F","#474F93")
  labels <- c("Rare + shift","Rare - shift","Mixed shifts")
  mechanisms <- c("rare_positive","rare_negative","multi")
  band <- range(100*(x$gap_improvement-1.96*x$mcse),100*(x$gap_improvement+1.96*x$mcse),0)
  for (comp in c("balanced","imbalanced")) for(budget in v3_budgets) {
    ds <- x[x$composition==comp & x$budget==budget,]
    base <- ds[ds$mechanism=="common",]
    plot(c(0,.12),c(0,0),type="n",ylim=band,xlim=c(-.004,.124),xaxt="n",
         xlab="Shift magnitude",ylab="Worst-gap improvement (pp)",
         main=sprintf("%s  |  %d labels",if(comp=="balanced")"Balanced" else "Imbalanced",budget))
    abline(h=0,lty=2,col="grey70")
    axis(1,at=c(0,.04,.08,.12))
    for(j in 1:3) {
      v <- ds[ds$mechanism==mechanisms[j],]; v <- rbind(base,v[order(v$eta),])
      pos <- v$eta; pos[-1] <- pos[-1]+c(-.0012,0,.0012)[j]
      y <- 100*v$gap_improvement; err <- 100*1.96*v$mcse
      segments(pos,y-err,pos,y+err,col=colors[j],lwd=1.2)
      lines(pos,y,type="b",col=colors[j],pch=c(1,16,2)[j],lty=j,cex=.75)
    }
  }
  par(xpd=NA)
  mtext("At zero shift magnitude all three curves share the common-shift experiment. Bars show mean paired improvement +/- 1.96 Monte Carlo SE.",side=1,outer=TRUE,line=.85,cex=.75)
  legend("bottomright",labels,col=colors,lty=1:3,pch=c(1,16,2),cex=.74,bty="n")
}

v3_verify_unblind <- function(run,simulation_file) {
  need <- c("UNBLINDED.json","SEALED.json","run_completed.json")
  if (!all(file.exists(file.path(run,need)))) stop("Unified A/B/C release is incomplete, refusing external results")
  seal_path <- file.path(run,"SEALED.json")
  unlock <- jsonlite::fromJSON(file.path(run,"UNBLINDED.json"))
  seal <- jsonlite::fromJSON(seal_path,simplifyVector=FALSE)
  sha <- function(path) digest::digest(file=path,algo="sha256",serialize=FALSE)
  plan_hash <- "2d651c078f049e614eb17da0a419e219695d9d5856f6153d90ca3666ad2ef7f0"
  stopifnot(identical(unlock$plan_sha256,plan_hash),identical(sha("EXPERIMENT_PLAN.md"),plan_hash),
            identical(unlock$seal_sha256,sha(seal_path)))
  expected <- unlist(seal$files,use.names=TRUE)
  required <- c("predictions_a.csv.gz","predictions_b.csv.gz","c_masks.csv.gz","c_test.csv",
                "label_ledger.csv.gz","c_atom_fits.csv")
  stopifnot(all(required %in% names(expected)))
  for(nm in required) {
    if (!identical(sha(file.path(run,nm)),unname(expected[[nm]]))) stop("Sealed file hash mismatch: ",nm)
  }
  sim_key <- "extension/simulation-v3-20261127/s_predictions.csv.gz"
  if (!identical(sha(simulation_file),seal$inputs[[sim_key]])) stop("Simulation file differs from the sealed input")
  for (script in c("extension/analyze.R","extension/analyze_v3.R")) {
    if (!identical(sha(script),seal$code[[script]])) stop("R code differs from the unified seal: ",script)
  }
  invisible(unlock)
}
v3_analyze <- function(run = "extension/formal-v3-20261127", simulation_file) {
  stopifnot(identical(Sys.getenv("RSTUDIO"),"1"))
  restore_rng <- v3_enter_rng(); on.exit(restore_rng(),add=TRUE)
  unlock <- v3_verify_unblind(run,simulation_file)
  out <- file.path(run,"results")
  if(file.exists(file.path(out,"RSTUDIO_V3_COMPLETE.txt"))) stop("Completed results already exist.")
  log_path <- file.path(run,paste0("RSTUDIO_V3_",format(Sys.time(),"%Y%m%d_%H%M%S"),".log"))
  con <- base::file(log_path,"wt",encoding="UTF-8"); sink(con,split=TRUE)
  on.exit({sink();close(con)},add=TRUE)
  cat(format(Sys.time(),tz="UTC",usetz=TRUE),"START RStudio",Sys.getpid(),R.version.string,"\n")
  cat("Unified release",unlock$opened_utc,"SHA256",unlock$seal_sha256,"\n")
  if (!file.exists(file.path(out,"AB_ANALYSIS_COMPLETE.txt"))) {
    old_out <- out
    if (dir.exists(out)) {
      old_out <- paste0(out,"_incomplete_",format(Sys.time(),"%Y%m%d_%H%M%S"))
      if (!file.rename(out,old_out)) stop("Cannot archive incomplete statistical outputs")
      cat("Archived interrupted legacy A/B output at",old_out,"\n")
    }
    new_scope <- new.env(parent=globalenv())
    new_scope$commandArgs <- function(trailingOnly=TRUE)c(run,out)
    new_scope$v3_seed_protocol <- TRUE
    sys.source("extension/analyze.R",envir=new_scope)
    writeLines("A/B tables and paired intervals written in RStudio.",file.path(out,"AB_ANALYSIS_COMPLETE.txt"))
  }
  cat(format(Sys.time(),tz="UTC",usetz=TRUE),"A/B tables ready; resampling C\n")
  aa <- read.csv(file.path(out,"a_coverage.csv"),stringsAsFactors=FALSE)
  ww <- read.csv(file.path(out,"a_worst_group.csv"),stringsAsFactors=FALSE)
  ww <- ww[ww$metric=="worst_shortfall",c("cohort","method","estimate","lower_95","upper_95")]
  names(ww)[3:5] <- c("cohort_worst_shortfall","gap_lower_95","gap_upper_95")
  v3_write(merge(aa,ww,by=c("cohort","method"),sort=FALSE),out,"table2_source_external.csv")
  v3_c_tables(run,out)
  cat(format(Sys.time(),tz="UTC",usetz=TRUE),"C tables ready; analyzing S\n")
  v3_simulation(simulation_file,out)
  writeLines(capture.output(sessionInfo()),file.path(out,"r_session.txt"))
  writeLines(c("V3_RSTUDIO_COMPLETE",paste("RStudio PID",Sys.getpid()),
               paste("UTC",format(Sys.time(),tz="UTC",usetz=TRUE)),paste("Raw input",run),
               paste("Simulation input",simulation_file),paste("Seal",unlock$seal_sha256),
               "C intervals: 10000 common patch resamples per comparison, 30 fixed label allocations.",
               "Gap effect primary = B-C; secondary = C-B. Coverage and size effects = C-B throughout."),
             file.path(out,"RSTUDIO_V3_COMPLETE.txt"))
  cat("V3_RSTUDIO_COMPLETE",out,"\n")
  invisible(out)
}

# Exercise the completed C/S reporting pipeline on generated scores, group IDs
# and label ledgers. The fixture uses no archive or external predictions.
v3_reporting_fixture <- function(out="ide/outputs/v3-r-fixture/reporting") {
  stopifnot(identical(Sys.getenv("RSTUDIO"),"1"))
  dir.create(out,recursive=TRUE,showWarnings=FALSE)
  run <- tempfile(); dir.create(run); on.exit(unlink(run,recursive=TRUE))
  n <- 90L
  ref <- data.frame(record_id=paste0("test:",seq_len(n)),true_label=rep(0:8,10),
                    pred_label=rep(0:8,each=10))
  write.csv(ref,file.path(run,"c_test.csv"),row.names=FALSE)
  cm <- gzfile(file.path(run,"c_masks.csv.gz"),"wt")
  writeLines(paste(c("repeat","budget","method",ref$record_id),collapse=","),cm)
  ll <- list(); af <- list(); set.seed(71)
  scores <- matrix(runif(n*9L),n,9L)
  for(r in 0:29) for(bu in v3_budgets) for(j in seq_along(v3_methods)) {
    m <- v3_methods[j]; key <- paste(r,bu,m,sep="/")
    limit <- pmin(.999,.7+.025*(ref$pred_label %% 4L)+.0005*bu+.02*sin(j+r))
    masks <- rowSums((scores<=limit)*rep(2^(0:8),each=n))
    writeLines(paste(c(r,bu,m,masks),collapse=","),cm)
    ids <- seq_len(bu)
    if(m=="matched_correction") ids <- tail(ids,bu/2)
    ll[[key]] <- data.frame(repeat_index=r,budget=bu,method=m,rank=ids,
      record_id=paste0("reserve:",ids),role=ifelse(j>=4 & ids<=bu/2,"fit_select","calibration"))
    if(j>=4) af[[key]] <- data.frame(repeat_index=r,budget=bu,method=m,atom=0:6,
                  adapt_n=seq(0,6),b=seq(0,.06,.01),selected_lambda="common")
  }
  close(cm)
  ledger <- do.call(rbind,ll); names(ledger)[1]<-"repeat"
  cn <- gzfile(file.path(run,"label_ledger.csv.gz"),"wt"); write.csv(ledger,cn,row.names=FALSE); close(cn)
  atom <- do.call(rbind,af); names(atom)[1]<-"repeat"
  write.csv(atom,file.path(run,"c_atom_fits.csv"),row.names=FALSE)
  v3_c_tables(run,out,expected_patches=n,draws=20L)
  summary <- read.csv(file.path(out,"c_budget_summary.csv"))
  stopifnot(nrow(summary)==144L,all(summary$n[summary$group=="Overall"]==n))

  dd <- expand.grid(seed=271300:271599,budget=v3_budgets,composition=c("balanced","imbalanced"),
                    method=c("uniform","penalized"),scenario=1:10, stringsAsFactors=FALSE)
  dd$mechanism <- c("common",rep(c("rare_positive","rare_negative","multi"),3))[dd$scenario]
  dd$eta <- c(0,rep(c(.04,.08,.12),each=3))[dd$scenario]
  rr <- ifelse(dd$method=="uniform",.87,.88)+dd$eta*(dd$method=="penalized")
  dd$G1 <- dd$G2 <- dd$G3 <- dd$G4 <- rr
  dd$overall_coverage <- dd$atom4_coverage <- rr
  sf <- file.path(run,"pseudo_scores.csv.gz"); conn <- gzfile(sf,"wt")
  write.csv(dd,conn,row.names=FALSE);close(conn)
  v3_simulation(sf,out)
  cmp <- read.csv(file.path(out,"s_mechanism_contrasts.csv"))
  stopifnot(nrow(cmp)==4L,all(abs(cmp$mean_difference-.02)<1e-12),all(abs(cmp$mcse)<1e-12))
  writeLines(c("V3_R_REPORT_FIXTURE_PASS",paste("PID",Sys.getpid()),R.version.string,
    "C and S reporting including fixed rank labels, input/ledger reading, bootstrap witnesses, simulation MCSE and both figures.",
    "Synthetic group-contrast gain 0.02 in all four designated simulation rows."),
    file.path(out,"RSTUDIO_REPORT_FIXTURE.txt"))
  message("V3_R_REPORT_FIXTURE_PASS")
}
