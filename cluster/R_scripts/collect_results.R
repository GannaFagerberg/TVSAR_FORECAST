#!/usr/bin/env Rscript
args <- commandArgs(trailingOnly=TRUE)
root <- if (length(args)>=1L) args[1] else 'results_R_forecasts'
model <- if (length(args)>=2L) args[2] else 'msarima_fixed'
p <- file.path(root, model)
files <- sprintf('origin_%04d.csv', 1:52)
metrics <- sprintf('origin_%04d_metrics.csv', 1:52)
missing <- files[!file.exists(file.path(p,files))]
if (length(missing)) stop('Missing forecast results: ', paste(missing,collapse=', '))
missing_m <- metrics[!file.exists(file.path(p,metrics))]
if (length(missing_m)) stop('Missing metrics: ', paste(missing_m,collapse=', '))
all_fc <- do.call(rbind, lapply(file.path(p,files), read.csv))
all_m <- do.call(rbind, lapply(file.path(p,metrics), read.csv))
stopifnot(nrow(all_fc)==52L*168L, nrow(all_m)==52L)
write.csv(all_fc,file.path(p,'all_forecasts.csv'),row.names=FALSE)
write.csv(all_m,file.path(p,'all_origin_metrics.csv'),row.names=FALSE)
summary <- data.frame(
  model=model,
  MAE_median=mean(abs(all_fc$actual-all_fc$median)),
  RMSE_median=sqrt(mean((all_fc$actual-all_fc$median)^2)),
  MAE_mean=mean(abs(all_fc$actual-all_fc$mean)),
  RMSE_mean=sqrt(mean((all_fc$actual-all_fc$mean)^2)),
  coverage80=mean(all_fc$actual>=all_fc$lower80 & all_fc$actual<=all_fc$upper80),
  coverage90=mean(all_fc$actual>=all_fc$lower90 & all_fc$actual<=all_fc$upper90),
  coverage95=mean(all_fc$actual>=all_fc$lower95 & all_fc$actual<=all_fc$upper95),
  width80=mean(all_fc$upper80-all_fc$lower80),
  width90=mean(all_fc$upper90-all_fc$lower90),
  width95=mean(all_fc$upper95-all_fc$lower95),
  total_fit_seconds=sum(all_m$fit_seconds)
)
write.csv(summary,file.path(p,'summary.csv'),row.names=FALSE)
horizon <- do.call(rbind,lapply(split(all_fc, all_fc$horizon),function(d) data.frame(
  horizon=d$horizon[1L],
  MAE_median=mean(abs(d$actual-d$median)),
  coverage80=mean(d$actual>=d$lower80 & d$actual<=d$upper80),
  coverage90=mean(d$actual>=d$lower90 & d$actual<=d$upper90),
  coverage95=mean(d$actual>=d$lower95 & d$actual<=d$upper95),
  width80=mean(d$upper80-d$lower80),
  width90=mean(d$upper90-d$lower90),
  width95=mean(d$upper95-d$lower95)
)))
horizon <- horizon[order(horizon$horizon),]
write.csv(horizon,file.path(p,'horizon_summary.csv'),row.names=FALSE)
print(summary)
