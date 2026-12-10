# Equal-weight predictive mixture of SNAIVE(24), SNAIVE(168), SNAIVE(8736)
# Uses previously saved forecasts; no model refitting.
results_dir <- 'C:/Users/Anna Fagerberg/Desktop/results'
#periods <- c(24, 168, 8736)
#periods <- c(24, 168)
periods <- c(168, 8736)
weights <- rep(1/length(periods), length(periods))
origins <- 21:52
H <- 168L
levels <- c(80, 90, 95)
M <- 2000L # deterministic midpoint quantiles per component for CRPS
out <- file.path(results_dir, 'results_snaive_combined_21_52')
dir.create(out, recursive=TRUE, showWarnings=FALSE)
stopifnot(length(weights)==length(periods), all(weights>0), abs(sum(weights)-1)<1e-10)

read_model <- function(s) {
  f <- file.path(results_dir, sprintf('results_snaive%d_21_52',s),
                 sprintf('snaive%d_forecasts_21_52.csv',s))
  if (!file.exists(f)) stop('Missing file: ',f)
  d <- read.csv(f, check.names=FALSE)
  if (!'origin' %in% names(d) && 'origin_id' %in% names(d)) d$origin <- d$origin_id
  required <- c('origin','horizon','actual','median','mu_log_raw','sigma_log_raw')
  if (!all(required %in% names(d))) stop(f, ': missing ',paste(setdiff(required,names(d)),collapse=', '))
  d <- d[d$origin %in% origins & d$horizon %in% seq_len(H),]
  d <- d[order(d$origin,d$horizon),]
  stopifnot(nrow(d)==length(origins)*H,
            all(d$origin==rep(origins,each=H)),
            all(d$horizon==rep(seq_len(H),length(origins))),
            all(is.finite(d$actual)),all(d$actual>0),
            all(is.finite(d$mu_log_raw)),all(is.finite(d$sigma_log_raw)),all(d$sigma_log_raw>0))
  if (!isTRUE(all.equal(d$median,exp(d$mu_log_raw),tolerance=1e-5)))
    stop('Saved medians disagree with raw log means: ',f)
  d
}
D <- lapply(periods,read_model)
ref <- D[[1]]
for (d in D) {
  stopifnot(isTRUE(all.equal(d$actual,ref$actual,tolerance=1e-9)))
  if ('timestamp' %in% names(ref) && 'timestamp' %in% names(d))
    stopifnot(identical(as.character(d$timestamp),as.character(ref$timestamp)))
}
mu <- do.call(cbind,lapply(D,`[[`,'mu_log_raw'))
sig <- do.call(cbind,lapply(D,`[[`,'sigma_log_raw'))
base <- ref[,intersect(c('origin','horizon','timestamp','actual'),names(ref))]

# Exact marginal mixture quantiles, calculated on log scale for stability.
mix_q <- function(p,m,s,w) {
  bounds <- qnorm(p,m,s)
  if (diff(range(bounds)) < 1e-12) return(exp(bounds[1]))
  exp(uniroot(function(z) sum(w*pnorm(z,m,s))-p,
              interval=range(bounds)+c(-1e-10,1e-10),tol=1e-10)$root)
}
# Weighted empirical CRPS: E|X-y| - 0.5 E|X-X'|.
# Deterministic quantile approximation, O(M log M), no random seed required.
crps_mix <- function(y,m,s,w) {
  z <- (seq_len(M)-0.5)/M
  x <- unlist(Map(function(a,b) qlnorm(z,a,b),m,s),use.names=FALSE)
  v <- rep(w/M,each=M)
  i <- order(x); x <- x[i]; v <- v[i]
  sum(v*abs(x-y))-sum(v*x*(2*cumsum(v)-v-1))
}
# Stable log-density of mixture on original MW scale.
lps_mix <- function(y,m,s,w) {
  a <- log(w)+dlnorm(y,m,s,log=TRUE); b <- max(a)
  if (!is.finite(b)) return(b)
  b+log(sum(exp(a-b)))
}
make_forecasts <- function(name,idx,w) {
  d <- base; d$model <- name
  d$median <- d$mean <- d$CRPS <- d$LPS <- d$average_component_median <- NA_real_
  for (lev in levels) {
    d[[paste0('lower',lev)]] <- NA_real_; d[[paste0('upper',lev)]] <- NA_real_
  }
  for (i in seq_len(nrow(d))) {
    m <- mu[i,idx]; s <- sig[i,idx]; y <- d$actual[i]
    d$median[i] <- mix_q(.5,m,s,w)
    d$mean[i] <- sum(w*exp(m+s^2/2))
    d$average_component_median[i] <- sum(w*exp(m))
    d$CRPS[i] <- crps_mix(y,m,s,w)
    d$LPS[i] <- lps_mix(y,m,s,w)
    for (lev in levels) {
      a <- (1-lev/100)/2
      d[[paste0('lower',lev)]][i] <- mix_q(a,m,s,w)
      d[[paste0('upper',lev)]][i] <- mix_q(1-a,m,s,w)
    }
  }
  d
}
models <- c(sprintf('SNAIVE(%d)',periods),'CSNAIVE')
F <- lapply(seq_along(periods),function(j) make_forecasts(models[j],j,1))
F[[length(models)]] <- make_forecasts('CSNAIVE',seq_along(periods),weights)
all_fc <- do.call(rbind,F)
combined <- F[[length(F)]]
write.csv(combined,file.path(out,'snaive_combined_forecasts_21_52.csv'),row.names=FALSE)
write.csv(all_fc,file.path(out,'all_forecasts_21_52.csv'),row.names=FALSE)
# Save mixture parameters for exact density/quantiles or later Julia evaluation.
pars <- do.call(rbind,lapply(seq_along(periods),function(j)
  data.frame(origin=base$origin,horizon=base$horizon,period=periods[j],weight=weights[j],mu_log_raw=mu[,j],sigma_log_raw=sig[,j])))
write.csv(pars,file.path(out,'mixture_parameters_21_52.csv'),row.names=FALSE)

metrics <- function(d) {
  e <- d$actual-d$median
  ans <- c(N=nrow(d),MAE_MW=mean(abs(e)),RMSE_MW=sqrt(mean(e^2)),
           WAPE_pct=100*sum(abs(e))/sum(abs(d$actual)),CRPS_MW=mean(d$CRPS),LPS_MW=mean(d$LPS))
  for (lev in levels) {
    l <- d[[paste0('lower',lev)]]; u <- d[[paste0('upper',lev)]]
    y <- d$actual; a <- 1-lev/100
    vals <- c(mean(y>=l & y<=u),mean(u-l),mean(u-l+2/a*(pmax(l-y,0)+pmax(y-u,0))))
    names(vals) <- paste0(c('Coverage','Width','IS'),lev)
    ans <- c(ans,vals)
  }
  as.data.frame(as.list(ans))
}
global <- do.call(rbind,lapply(F,function(d) cbind(model=d$model[1],metrics(d))))
by_group <- function(key) do.call(rbind,lapply(F,function(d)
  do.call(rbind,lapply(sort(unique(d[[key]])),function(k) {
    a <- data.frame(model=d$model[1],group=k); names(a)[2] <- key
    cbind(a,metrics(d[d[[key]]==k,]))
  }))))
horizon <- by_group('horizon'); origin <- by_group('origin')
for (nm in c('global','horizon','origin'))
  write.csv(get(nm),file.path(out,paste0('snaive_combined_',nm,'_metrics_21_52.csv')),row.names=FALSE)
print(global,row.names=FALSE)

# Plots comparing all four models (base R; no extra packages needed).
cols <- c('#0072B2','#D55E00','#009E73','#222222')
plot_metrics <- c('MAE_MW','RMSE_MW','Coverage95','Width95','IS95','CRPS_MW','LPS_MW')
for (metric in plot_metrics) {
  png(file.path(out,paste0('horizon_',metric,'.png')),width=1500,height=850,res=150)
  yy <- sapply(models,function(m) horizon[horizon$model==m,metric])
  lim <- range(yy,if(metric=='Coverage95') .95 else NULL,finite=TRUE)
  matplot(seq_len(H),yy,type='l',lty=1,lwd=c(1.7,1.7,1.7,2.7),col=cols,xlab='Forecast horizon (hours)',ylab=metric,ylim=lim)
  if (metric=='Coverage95') abline(h=.95,lty=2,col='grey50')
  legend('topright',legend=models,col=cols,lty=1,lwd=2,bty='n',cex=.85)
  dev.off()
  png(file.path(out,paste0('global_',metric,'.png')),width=1200,height=850,res=150)
  par(mar=c(7,4,2,1))
  vals <- global[[metric]]; ylim <- range(c(0,vals,if(metric=='Coverage95') .95 else NULL))*1.05
  barplot(vals,names.arg=models,col=cols,las=2,ylab=metric,ylim=ylim)
  if(metric=='Coverage95') abline(h=.95,lty=2,col='grey50')
  dev.off()
}
# Illustrative forecast paths and mixture 95% intervals, first and last evaluation origins.
for (o in range(origins)) {
  png(file.path(out,sprintf('forecast_origin_%04d.png',o)),width=1500,height=850,res=150)
  d <- combined[combined$origin==o,]; x <- d$horizon
  plot(x,d$actual,type='n',ylim=range(d$actual,d$lower95,d$upper95,unlist(lapply(F,function(a) a$median[a$origin==o]))),xlab='Forecast horizon (hours)',ylab='Demand (MW)',main=paste('Origin',o))
  polygon(c(x,rev(x)),c(d$lower95,rev(d$upper95)),col=adjustcolor('grey60',alpha.f=.3),border=NA)
  for (j in seq_along(F)) lines(x,F[[j]]$median[F[[j]]$origin==o],col=cols[j],lwd=2)
  lines(x,d$actual,col='black',lty=2,lwd=2)
  legend('topright',legend=c(models,'Actual','CSNAIVE 95% PI'),col=c(cols,'black','grey60'),lty=c(rep(1,length(models)),2,1),lwd=c(rep(2,length(models)+1),7),bty='n',cex=.8)
  dev.off()
}
cat('\nSaved results to:',out,'\n')

###############
### RESULTS
##############


results_dir <- "C:/Users/Anna Fagerberg/Desktop/results"

out <- file.path(
  results_dir,
  "results_snaive_combined_21_52"
)

global <- read.csv(
  file.path(out, "snaive_combined_global_metrics_21_52.csv")
)

# Point forecast accuracy
point_metrics <- global[, c(
  "model",
  "MAE_MW",
  "RMSE_MW",
  "WAPE_pct"
)]

print(point_metrics, row.names = FALSE, digits = 5)


prob_metrics <- global[, c(
  "model",
  "Coverage95",
  "Width95",
  "IS95",
  "CRPS_MW",
  "LPS_MW"
)]

print(prob_metrics, row.names = FALSE, digits = 5)


summary_global <- global[, c(
  "model",
  "MAE_MW",
  "RMSE_MW",
  #"WAPE_pct",
  "Coverage95",
  "Width95",
  "IS95",
  "CRPS_MW"
  #"LPS_MW"
)]

print(summary_global, row.names = FALSE, digits = 5)

View(summary_global)


baseline <- global[global$model == "SNAIVE(168)", ]

improvement <- data.frame(
  Model = global$model,
  
  MAE_improvement = 100 *
    (1 - global$MAE_MW / baseline$MAE_MW),
  
  RMSE_improvement = 100 *
    (1 - global$RMSE_MW / baseline$RMSE_MW),
  
  IS95_improvement = 100 *
    (1 - global$IS95 / baseline$IS95),
  
  CRPS_improvement = 100 *
    (1 - global$CRPS_MW / baseline$CRPS_MW)
)

print(improvement, row.names = FALSE, digits = 4)