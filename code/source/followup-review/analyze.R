# Source this file with chdir=TRUE in native RStudio.
(function() {
 stopifnot(Sys.getenv("RSTUDIO")=="1")
 receipt <- jsonlite::fromJSON("PYTHON_COMPLETE.json")
 sha <- function(p) digest::digest(file=p,algo="sha256",serialize=FALSE)
 for(p in names(receipt$files)) stopifnot(sha(p)==receipt$files[[p]])
 stopifnot(sha("PLAN.md")==receipt$plan_sha256)
 con <- file("RSTUDIO.log","at");sink(con,split=TRUE);on.exit({sink();close(con)})
 cat("RStudio",Sys.getpid(),format(Sys.time(),tz="UTC"),"UTC\n")
 wr <- function(x,p) write.csv(x,p,row.names=FALSE,na="NA")
 ratio <- function(a,b) if(b>0)a/b else NA_real_
 metrics <- function(err,referred,nref) {
   n <- length(err); e <- sum(err); a <- n-nref; missed <- e-referred
   c(review=nref/n, hits=referred, accepted_errors=missed, auto_risk=ratio(missed,a),
     captured=ratio(referred,e),error_on_referrals=ratio(referred,nref),
     missed_per1000=1000*missed/n, break_even_time_multiplier=ratio(n,nref),
     hypothetical_net_errors_removed_per1000=1000*(.8*referred-.05*(nref-referred))/n)
 }
 # Hand fixture: two reviewed patches contain one of two errors; one error stays unattended.
 z<-metrics(c(TRUE,FALSE,TRUE,FALSE),1,2)
 stopifnot(z["auto_risk"]==.5,z["missed_per1000"]==250,z["captured"]==.5,
           is.na(metrics(c(TRUE,FALSE),1,2)["auto_risk"]))
 bounds <- function(errors,sz) {
   candidates <- sort(unique(unlist(lapply(sz,function(n)(0:n)/n))))
   best <- candidates[which(vapply(candidates,function(h) sum(floor(h*sz+1e-10))>=errors,logical(1)))[1]]
   c(min_possible_worst=best,max_possible_worst=min(1,errors/min(sz)))
 }
 stopifnot(all.equal(unname(bounds(2,c(2,2))),c(.5,1)))
 scope<-new.env(parent=globalenv())
 # Helpers for exact decoding, no v3 analysis is executed.
 sys.source("../extension/analyze_v3.R",envir=scope)
 run<-"../extension/formal-v3-20261127"
 p<-read.csv("patches.csv");ref<-read.csv(file.path(run,"c_test.csv"))
 test<-p[match(ref$record_id,paste0("test:",p$id)),]
 stopifnot(nrow(p)==7180,nrow(test)==5744,all(test$test==1),all(test$label==ref$true_label))
 masks<-scope$v3_read_masks(run,ref);methods<-c("local_split_cp","source_plus_correction","penalized")
 err<-test$pred!=test$label
 ord<-order(-test$min_score,test$id)
 rows<-list();j<-0L
 for(m in methods) for(i in 1:30) {
   mask<-masks[[paste0(m,"/128")]][,i]
   refer<-!(mask %in% 2^(0:8)); k<-sum(refer)
   vals<-list(singleton=metrics(err,sum(err[refer]),k),confidence=metrics(err,sum(err[head(ord,k)]),k),
              random_expected=metrics(err,sum(err)*k/length(err),k))
   for(pol in names(vals)){j<-j+1L;rows[[j]]<-data.frame(draw=i-1L,method=m,policy=pol,as.list(vals[[pol]]))}
 }
 bydraw<-do.call(rbind,rows); wr(bydraw,"review_per_draw.csv")
 witness<-read.csv("mask_witness.csv")
 chk<-merge(witness,subset(bydraw,policy=="singleton"),by=c("draw","method"))
 stopifnot(nrow(chk)==90,all(chk$wrong_accepted==chk$accepted_errors),all(chk$accepted==round(nrow(test)*(1-chk$review))))
 avg<-aggregate(bydraw[,4:ncol(bydraw)],by=bydraw[c("method","policy")],FUN=mean)
 wr(avg,"review_summary.csv")
 ab<-merge(subset(bydraw,policy=="singleton"),subset(bydraw,policy=="confidence"),by=c("draw","method"))
 ab$extra_caught_per1000<-1000*(ab$hits.x-ab$hits.y)/nrow(test)
 wr(ab[c("draw","method","extra_caught_per1000")],"paired_review.csv")
 paired<-do.call(rbind,lapply(split(ab,ab$method),function(z)data.frame(method=z$method[1],
   mean=mean(z$extra_caught_per1000),min=min(z$extra_caught_per1000),max=max(z$extra_caught_per1000),
   wins=sum(z$extra_caught_per1000>0),ties=sum(z$extra_caught_per1000==0),losses=sum(z$extra_caught_per1000<0))))
 wr(paired,"paired_summary.csv")
 wr(rbind(all_auto=metrics(err,0,0),all_review=metrics(err,sum(err),length(err))) |> as.data.frame() |>
   transform(policy=c("all_auto","all_review")),"endpoints.csv")
 cuts<-read.csv("refit_thresholds.csv");led<-read.csv("label_ledger.csv")
 orders<-split(led,led$seed);stopifnot(length(orders)==500,all(!led$id %in% test$id))
 stopifnot(all(vapply(orders,function(x)identical(x$rank,1:128)&&!anyDuplicated(x$id),logical(1))))
 source<-jsonlite::fromJSON(file.path(run,"c_config.json"))$source_by_atom
 for(seed in names(orders)){
   a<-p[match(orders[[seed]]$id,p$id),]
   q<-function(x)sort(x)[117]
   fit<-cuts[cuts$seed==as.integer(seed),]
   stopifnot(max(abs(as.numeric(fit[fit$method=="local_split_cp",3:9])-q(a$true_score)))<1e-12,
    max(abs(as.numeric(fit[fit$method=="source_plus_correction",3:9])-source-q(a$true_score-source[a$atom+1])))<1e-12)
 }
 groups<-lapply(list(0:2,1:3,2:4,3:5,4:8),function(ids)test$pred %in% ids)
 stopifnot(nrow(cuts)==1500, all(table(cuts$method)==500),all(lengths(lapply(groups,which))>0))
 rates<-t(vapply(seq_len(nrow(cuts)),function(i){
   t<-unlist(cuts[i,3:9],use.names=FALSE); h<-test$true_score<=t[test$atom+1L]
   vapply(groups,function(g)mean(h[g]),numeric(1))}, numeric(5)))
 colnames(rates)<-paste0("G",1:5)
 runs<-cbind(cuts[,1:2],as.data.frame(rates));runs$gap<-pmax(0,.9-apply(rates,1,min))
 wr(runs,"risk_per_draw.csv")
 risk<-do.call(rbind,lapply(split(runs,runs$method),function(x){
   events<-sum(x$gap>.02+1e-12);ci<-binom.test(events,nrow(x))$conf.int
   data.frame(method=x$method[1],draws=nrow(x),events,probability=events/nrow(x),MC_lower=ci[1],MC_upper=ci[2],
       mean_gap=mean(x$gap),p90_gap=unname(quantile(x$gap,.90)),gap_of_mean_group_rates=max(0,.9-min(colMeans(x[3:7]))))
 }))
 stopifnot(nrow(risk)==3L, !anyDuplicated(risk$method), all(risk$draws==500L))
 wr(risk,"risk_summary.csv")
 sz<-rep(length(p$id)%/%25,25);sz[seq_len(nrow(p)%%25)]<-sz[seq_len(nrow(p)%%25)]+1L
 ne<-sum(p$label!=p$pred)
 wr(data.frame(n=nrow(p),errors=ne,min_size=min(sz),max_size=max(sz),as.list(bounds(ne,sz))),"slide_sensitivity.csv")
 png("review_and_risk.png",width=2000,height=870,res=160)
 par(mfrow=c(1,2),mar=c(4.2,4.8,3,1))
 morder<-methods; cols<-c("#277e7b","#b15a36","#496498"); labels<-c("Local","Common","Group")
 point<-function(pol){x<-subset(avg,policy==pol);x[match(morder,x$method),]}
 x<-point("singleton");y<-point("confidence")
 barplot(rbind(x$missed_per1000,y$missed_per1000),beside=TRUE,names.arg=labels,
   col=c("#368480","#8995ad"),ylab="Unreviewed top-1 errors per 1,000 patches",
   main="At equal review volume",legend.text=c("Singleton rule","Confidence rank"),args.legend=list(bty="n",cex=.78))
 x<-risk[match(morder,risk$method),]; at<-barplot(100*x$probability,names.arg=labels,col=cols,
   ylim=c(0,100),ylab="Draws with worst group coverage below 88% (%)",main="500 target label draws")
 arrows(at,100*x$MC_lower,at,100*x$MC_upper,angle=90,code=3,length=.055);dev.off()
 cat("PASS. Verified shared IDs, 90 archived mask counts, 500 local and common thresholds; interval conditional on fixed pool.\n")
 print(sessionInfo())
 writeLines(c("PASS",receipt$plan_sha256,sha("analyze.R"),as.character(Sys.time()),paste("RStudio PID",Sys.getpid())),"RSTUDIO_COMPLETE.txt")
})()

