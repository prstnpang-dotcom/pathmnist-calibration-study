# Copy the previously accepted R computation and assemble the two prespecified
# panels from the released R analyses. No new model or calibration is fitted.
v3_paper_tables <- function(report) {
  accepted <- "ide/outputs/rstudio-20261127-055411/table3_comparison.csv"
  tab <- read.csv(accepted,stringsAsFactors=FALSE)
  stopifnot(nrow(tab)==55L, sum(tab$result=="within_tolerance")==50L,
            file.copy(accepted,file.path(report,"table1_original_reproduction.csv"),overwrite=TRUE))
  tab <- read.csv(file.path(report,"table3_target_128.csv"),stringsAsFactors=FALSE)
  eff <- read.csv(file.path(report,"c_effects.csv"),stringsAsFactors=FALSE)
  overall <- tab[tab$group=="Overall",c("method","n","coverage","set_size","mean_repeated_gap","freq_gap_over_2pp")]
  for (g in paste0("G",1:5)) {
    sub <- tab[tab$group==g,]
    ix <- match(overall$method,sub$method)
    overall[[paste0(g,"_n")]] <- sub$n[ix]
    overall[[paste0(g,"_coverage")]] <- sub$coverage[ix]
  }
  stopifnot(nrow(overall)==6L,all(overall$n==5744L))
  write.csv(overall,file.path(report,"table3_panel_A.csv"),row.names=FALSE)
  paired <- eff[eff$contrast=="primary_128",]
  paired$direction <- ifelse(paired$metric=="gap","B minus C","C minus B")
  write.csv(paired,file.path(report,"table3_panel_B.csv"),row.names=FALSE)
}
