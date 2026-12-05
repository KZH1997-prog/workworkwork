args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 4) {
  stop("usage: plot_primary_calibration.R PROJECT_DIR OOF_CSV COHORT_CSV FIGURE_NAME", call. = FALSE)
}

project_dir <- normalizePath(args[[1]], winslash = "/", mustWork = TRUE)
oof_file <- normalizePath(args[[2]], winslash = "/", mustWork = TRUE)
cohort_file <- normalizePath(args[[3]], winslash = "/", mustWork = TRUE)
figure_name <- args[[4]]
required_packages <- c("ggplot2", "dplyr", "readr", "tidyr", "patchwork", "ragg", "svglite")
missing_packages <- required_packages[!vapply(required_packages, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing_packages)) {
  stop("Install required R packages: ", paste(missing_packages, collapse = ", "), call. = FALSE)
}

export_publication_figures <- function(p, figures_dir, name, width, height, dpi = 1200) {
  pdf_file <- file.path(figures_dir, paste0(name, ".pdf"))
  svg_file <- file.path(figures_dir, paste0(name, ".svg"))
  tiff_file <- file.path(figures_dir, paste0(name, "_1200dpi.tiff"))
  png_file <- file.path(figures_dir, paste0(name, "_web.png"))
  ggplot2::ggsave(pdf_file, p, width = width, height = height, units = "in",
                  device = grDevices::cairo_pdf, bg = "white")
  svglite::svglite(svg_file, width = width, height = height, bg = "white")
  print(p)
  grDevices::dev.off()
  ragg::agg_tiff(tiff_file, width = width, height = height, units = "in",
                 res = dpi, compression = "lzw", background = "white")
  print(p)
  grDevices::dev.off()
  ragg::agg_png(png_file, width = width, height = height, units = "in",
                res = 300, background = "white")
  print(p)
  grDevices::dev.off()
  for (path in c(pdf_file, svg_file, tiff_file, png_file)) cat("Exported:", path, "\n")
}

suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(readr)
  library(patchwork)
})

data_dir <- file.path(project_dir, "data")
figures_dir <- file.path(project_dir, "figures")
dir.create(data_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(figures_dir, recursive = TRUE, showWarnings = FALSE)

oof <- read_csv(oof_file, show_col_types = FALSE) %>% rename(resample = `repeat`)
cohort <- read_csv(cohort_file, show_col_types = FALSE)
required_oof <- c("ID", "resample", "fold", "model", "prediction", "y", "ipcw", "penalty")
required_cohort <- c("ID", "time", "event")
if (!all(required_oof %in% names(oof))) stop("OOF file lacks required columns", call. = FALSE)
if (!all(required_cohort %in% names(cohort))) stop("Cohort file lacks required columns", call. = FALSE)
if (anyNA(oof[required_oof]) || anyNA(cohort[required_cohort])) stop("Required fields contain missing values", call. = FALSE)
if (n_distinct(oof$ID) != 118L || n_distinct(oof$model) != 8L || n_distinct(oof$resample) != 10L) {
  stop("Unexpected primary OOF dimensions", call. = FALSE)
}
if (nrow(oof) != 118L * 8L * 10L) stop("Unexpected number of OOF rows", call. = FALSE)
if (any(oof$prediction <= 0 | oof$prediction >= 1)) stop("Predicted risks must lie strictly between 0 and 1", call. = FALSE)
if (!all(sort(unique(oof$y)) == c(0, 1))) stop("The three-year outcome must be binary", call. = FALSE)

profile <- tibble(
  rows = nrow(oof),
  participants = n_distinct(oof$ID),
  models = n_distinct(oof$model),
  repeats = n_distinct(oof$resample),
  folds = n_distinct(oof$fold),
  events_at_three_years = n_distinct(oof %>% filter(y == 1) %>% pull(ID)),
  zero_ipcw_rows = sum(oof$ipcw == 0),
  missing_required_values = sum(is.na(oof[required_oof]))
)
write_csv(profile, file.path(data_dir, "calibration_data_profile.csv"))

calibration_repeat <- oof %>%
  group_by(model, resample) %>%
  mutate(risk_group = ntile(prediction, 4L)) %>%
  ungroup() %>%
  group_by(model, resample, risk_group) %>%
  summarise(
    n = n(),
    predicted_risk = mean(prediction),
    observed_risk = sum(ipcw * y) / sum(ipcw),
    .groups = "drop"
  )

calibration_mean <- calibration_repeat %>%
  group_by(model, risk_group) %>%
  summarise(
    n_per_repeat = paste(range(n), collapse = "-"),
    predicted_risk = mean(predicted_risk),
    observed_risk = mean(observed_risk),
    observed_min = min(observed_risk),
    observed_max = max(observed_risk),
    .groups = "drop"
  ) %>%
  tidyr::separate(model, into = c("stage", "series"), sep = " \\| ", remove = FALSE) %>%
  mutate(
    stage = factor(stage, levels = c("Clinical", "Plasma", "MRI", "PHS")),
    series = factor(series, levels = c("No CDR-SB", "With CDR-SB"))
  )
write_csv(calibration_repeat, file.path(data_dir, "calibration_by_repeat.csv"))
write_csv(calibration_mean, file.path(data_dir, "calibration_plot_points.csv"))

null_rows <- list()
for (rep_value in sort(unique(oof$resample))) {
  repeat_data <- oof %>% filter(resample == rep_value, model == "Clinical | No CDR-SB")
  repeat_total <- 0
  for (fold_value in sort(unique(repeat_data$fold))) {
    test <- repeat_data %>% filter(fold == fold_value)
    train_ids <- setdiff(cohort$ID, test$ID)
    train <- cohort %>% filter(ID %in% train_ids)
    event_times <- sort(unique(train$time[train$event == 1 & train$time <= 3]))
    cumulative_hazard <- sum(vapply(event_times, function(t) {
      sum(train$event == 1 & train$time == t) / sum(train$time >= t)
    }, numeric(1)))
    null_risk <- 1 - exp(-cumulative_hazard)
    repeat_total <- repeat_total + sum(test$ipcw * (test$y - null_risk)^2) / nrow(cohort)
    null_rows[[length(null_rows) + 1L]] <- tibble(
      resample = rep_value,
      fold = fold_value,
      training_n = nrow(train),
      null_risk = null_risk,
      brier_contribution = sum(test$ipcw * (test$y - null_risk)^2) / nrow(cohort)
    )
  }
  null_rows[[length(null_rows) + 1L]] <- tibble(
    resample = rep_value,
    fold = NA_integer_,
    training_n = nrow(cohort),
    null_risk = NA_real_,
    brier_contribution = repeat_total
  )
}
null_details <- bind_rows(null_rows)
null_by_repeat <- null_details %>% filter(is.na(fold)) %>% transmute(resample, null_brier = brier_contribution)
null_summary <- null_by_repeat %>% summarise(
  repeats = n(),
  null_brier = mean(null_brier),
  minimum = min(null_brier),
  maximum = max(null_brier)
)
write_csv(null_details, file.path(data_dir, "null_brier_details.csv"))
write_csv(null_summary, file.path(data_dir, "null_brier_summary.csv"))

palette <- c(Clinical = "#404040", Plasma = "#0F4D92", MRI = "#007E77", PHS = "#9A4D8E")
shape_values <- c(Clinical = 16, Plasma = 17, MRI = 15, PHS = 18)
line_values <- c(Clinical = "solid", Plasma = "longdash", MRI = "dotdash", PHS = "dotted")

make_panel <- function(series_label, panel_tag) {
  panel_data <- calibration_mean %>% filter(series == series_label)
  ggplot(panel_data, aes(predicted_risk, observed_risk, colour = stage, shape = stage, linetype = stage)) +
    geom_abline(slope = 1, intercept = 0, colour = "#8A8A8A", linewidth = 0.65, linetype = "dashed") +
    geom_line(linewidth = 0.8) +
    geom_point(size = 2.7, stroke = 0.7) +
    scale_colour_manual(values = palette, drop = FALSE) +
    scale_shape_manual(values = shape_values, drop = FALSE) +
    scale_linetype_manual(values = line_values, drop = FALSE) +
    scale_x_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.2), expand = expansion(mult = 0)) +
    scale_y_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.2), expand = expansion(mult = 0)) +
    coord_fixed(ratio = 1, clip = "off") +
    labs(
      title = ifelse(series_label == "No CDR-SB", "Without CDR-SB", "With CDR-SB"),
      x = "Mean predicted three-year risk",
      y = "IPCW-observed three-year risk",
      colour = NULL,
      shape = NULL,
      linetype = NULL,
      caption = panel_tag
    ) +
    theme_classic(base_family = "Times New Roman", base_size = 12) +
    theme(
      axis.title = element_text(size = 12, face = "plain", colour = "black"),
      axis.text = element_text(size = 10.5, colour = "black"),
      axis.line = element_line(linewidth = 0.55, colour = "black"),
      axis.ticks = element_line(linewidth = 0.4, colour = "black"),
      plot.title = element_text(size = 12.5, face = "bold", hjust = 0.5, margin = margin(b = 6)),
      plot.caption = element_text(size = 11, face = "bold", hjust = 0.5, margin = margin(t = 8)),
      legend.text = element_text(size = 10.5),
      legend.key.width = grid::unit(1.25, "cm"),
      legend.margin = margin(0, 0, 3, 0),
      plot.margin = margin(6, 8, 0, 8)
    )
}

panel_a <- make_panel("No CDR-SB", "(A)")
panel_b <- make_panel("With CDR-SB", "(B)") + labs(y = NULL)
figure <- (panel_a | panel_b) +
  plot_layout(guides = "collect", widths = c(1, 1)) &
  theme(legend.position = "top", legend.direction = "horizontal")

export_publication_figures(
  p = figure,
  figures_dir = figures_dir,
  name = figure_name,
  width = 7.35,
  height = 4.45,
  dpi = 1200
)

cat("Data profile:\n")
print(profile)
cat("Null Brier summary:\n")
print(null_summary)
cat("Calibration points:\n")
print(calibration_mean)
