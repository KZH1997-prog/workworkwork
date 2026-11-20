library(survival)
args <- commandArgs(trailingOnly=TRUE)
out <- file.path(args[1], "results")
cohort_file <- if (length(args) >= 2) args[2] else "cohort_csf.csv"
output_name <- if (length(args) >= 3) args[3] else "finegray_csf"
d <- read.csv(file.path(out, cohort_file), check.names=FALSE)
for (nm in c("last", "index_date", "event_date")) d[[nm]] <- as.Date(d[[nm]])
has_year <- !is.na(d$death_year)
lower <- pmax(as.Date(paste0(d$death_year, "-01-01"), format="%Y-%m-%d"), d$last + 1, d$index_date + 1)
upper <- pmin(as.Date(paste0(d$death_year, "-12-31"), format="%Y-%m-%d"), as.Date("2026-10-17"))
stopifnot(all(lower[has_year] <= upper[has_year]))
d$age5 <- (d$Age - 70) / 5
d$zphs <- as.numeric(scale(d$PHS))
d$zptau <- as.numeric(scale(d$PlasmaPTAU181))
d$znfl <- as.numeric(scale(d$PlasmaNFL))

fit <- function(date, short_gap=FALSE) {
  t <- d
  # All recorded dementia events retain their observed dates.
  compete <- !is.na(date) & t$event == 0
  if (short_gap) compete <- compete & as.numeric(date - t$last) <= 365.25
  t$status <- factor(ifelse(compete, 2, t$event), levels=0:2,
                     labels=c("censor", "dementia", "death"))
  t$time[compete] <- as.numeric(date[compete] - t$index_date[compete]) / 365.25
  stopifnot(all(t$time > 0))
  fg <- finegray(Surv(time, status) ~ ID + age5 + APOE4 + CDRSB + zphs + zptau + znfl,
                 data=t, etype="dementia", id=ID)
  model <- coxph(Surv(fgstart, fgstop, fgstatus) ~ age5 + APOE4 + CDRSB + zphs + zptau + znfl,
                 weights=fgwt, cluster=ID, ties="breslow", data=fg)
  cif <- summary(survfit(Surv(time, status) ~ 1, data=t, id=ID), times=3, extend=TRUE)
  names <- c(names(coef(model)), "CIF3_dementia", "CIF3_death")
  transform <- function(r) qlogis(r)
  cif_risk <- cif$pstate[1, 2:3]
  p <- pmin(1-1e-8, pmax(1e-8, cif_risk))
  se <- cif$std.err[1, 2:3] / (p * (1-p))
  data.frame(term=names, estimate=c(coef(model), transform(p)),
             variance=c(diag(vcov(model)), se^2),
             competing=sum(compete), competing3=sum(compete & t$time <= 3),
             followup_extension_med=median(as.numeric(date[compete] - t$last[compete])),
             row.names=NULL)
}

set.seed(261112)
draw <- function() {
  v <- lower
  v[has_year] <- v[has_year] + floor(runif(sum(has_year)) *
                                     (as.numeric(upper[has_year] - lower[has_year]) + 1))
  v
}
dates <- replicate(100, draw(), simplify=FALSE)
raw <- do.call(rbind, c(
  lapply(seq_along(dates), function(i) cbind(scenario="Within year", draw=i, fit(dates[[i]]))),
  lapply(seq_along(dates), function(i) cbind(scenario="Gap within one year", draw=i, fit(dates[[i]], TRUE))),
  list(cbind(scenario="Earliest feasible", draw=1, fit(lower)),
       cbind(scenario="Latest feasible", draw=1, fit(upper)))))

pool <- function(x) {
  b <- if (nrow(x) > 1) var(x$estimate) else 0
  between <- (1+1/nrow(x))*b
  within <- mean(x$variance)
  df <- if (between > 0) (nrow(x)-1)*(1+within/between)^2 else Inf
  ci <- qt(.975, df)*sqrt(within+between)
  trans <- if (startsWith(x$term[1], "CIF")) plogis else exp
  data.frame(scenario=x$scenario[1], term=x$term[1], imputations=nrow(x),
             estimate=trans(mean(x$estimate)), lo=trans(mean(x$estimate)-ci),
             hi=trans(mean(x$estimate)+ci), deaths_min=min(x$competing),
             deaths_max=max(x$competing), deaths3_min=min(x$competing3),
             deaths3_max=max(x$competing3),
             median_extension_days=median(x$followup_extension_med))
}
res <- do.call(rbind, lapply(split(raw, list(raw$scenario, raw$term), drop=TRUE), pool))
write.csv(raw, file.path(out, paste0(output_name, "_imputations.csv")), row.names=FALSE)
write.csv(res, file.path(out, paste0(output_name, ".csv")), row.names=FALSE)
print(res[res$term %in% c("CDRSB", "CIF3_dementia", "CIF3_death"), ], row.names=FALSE)
