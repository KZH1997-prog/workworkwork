args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3) {
  stop("usage: plot_primary_validation_distributions.R PROJECT_DIR OOF_CSV FIGURE_NAME", call. = FALSE)
}

project_dir <- normalizePath(args[[1]], winslash = "/", mustWork = TRUE)
oof_file <- normalizePath(args[[2]], winslash = "/", mustWork = TRUE)
figure_name <- args[[3]]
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
  library(tidyr)
  library(patchwork)
})

data_dir <- file.path(project_dir, "data")
figures_dir <- file.path(project_dir, "figures")
dir.create(data_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(figures_dir, recursive = TRUE, showWarnings = FALSE)

oof <- read_csv(oof_file, show_col_types = FALSE) %>% rename(resample = `repeat`)
required <- c("ID", "resample", "fold", "model", "prediction", "y", "ipcw")
if (!all(required %in% names(oof))) stop("OOF file lacks required columns", call. = FALSE)
if (anyNA(oof[required])) stop("Required OOF fields contain missing values", call. = FALSE)
if (nrow(oof) != 118L * 8L * 10L) stop("Unexpected number of primary OOF rows", call. = FALSE)

weighted_auc <- function(y, p, w) {
  positive <- which(y == 1 & w > 0)
  negative <- which(y == 0 & w > 0)
  if (!length(positive) || !length(negative)) return(NA_real_)
  comparison <- outer(p[positive], p[negative], FUN = "-")
  score <- (comparison > 0) + 0.5 * (comparison == 0)
  pair_weight <- outer(w[positive], w[negative])
  sum(score * pair_weight) / sum(pair_weight)
}

labels <- oof %>%
  distinct(model) %>%
  separate(model, into = c("stage", "series"), sep = " \\| ", remove = FALSE)

fold_auc <- oof %>%
  group_by(model, resample, fold) %>%
  summarise(AUC = weighted_auc(y, prediction, ipcw), .groups = "drop") %>%
  filter(is.finite(AUC)) %>%
  mutate(level = "Outer-fold AUC")

repeat_auc <- oof %>%
  group_by(model, resample) %>%
  summarise(AUC = weighted_auc(y, prediction, ipcw), .groups = "drop") %>%
  mutate(fold = NA_integer_, level = "Complete-repeat AUC")

distribution <- bind_rows(fold_auc, repeat_auc) %>%
  left_join(labels, by = "model") %>%
  mutate(
    stage = factor(stage, levels = c("Clinical", "Plasma", "MRI", "PHS")),
    series = factor(series, levels = c("No CDR-SB", "With CDR-SB")),
    level = factor(level, levels = c("Outer-fold AUC", "Complete-repeat AUC"))
  )
write_csv(distribution, file.path(data_dir, "primary_auc_distributions.csv"))

palette <- c(Clinical = "#404040", Plasma = "#0F4D92", MRI = "#007E77", PHS = "#9A4D8E")
shape_values <- c(Clinical = 16, Plasma = 17, MRI = 15, PHS = 18)

make_panel <- function(series_label, level_label, tag) {
  panel <- distribution %>% filter(series == series_label, level == level_label)
  ggplot(panel, aes(stage, AUC, colour = stage, fill = stage)) +
    geom_boxplot(width = 0.58, outlier.shape = NA, alpha = 0.12, linewidth = 0.55) +
    geom_jitter(aes(shape = stage), width = 0.12, height = 0, size = 1.65, alpha = 0.72, stroke = 0.45) +
    scale_colour_manual(values = palette, drop = FALSE) +
    scale_fill_manual(values = palette, drop = FALSE) +
    scale_shape_manual(values = shape_values, drop = FALSE) +
    scale_y_continuous(limits = c(0.25, 1.0), breaks = seq(0.25, 1.0, 0.15), expand = expansion(mult = c(0, 0.03))) +
    labs(
      title = paste(ifelse(series_label == "No CDR-SB", "Without CDR-SB", "With CDR-SB"),
                    ifelse(level_label == "Outer-fold AUC", "outer folds", "complete repeats"), sep = ": "),
      x = NULL,
      y = "Three-year AUC",
      caption = tag
    ) +
    theme_classic(base_family = "Times New Roman", base_size = 11.5) +
    theme(
      axis.title = element_text(size = 11.5, colour = "black"),
      axis.text.x = element_text(size = 9.6, colour = "black", angle = 20, hjust = 1),
      axis.text.y = element_text(size = 10, colour = "black"),
      axis.line = element_line(linewidth = 0.5, colour = "black"),
      axis.ticks = element_line(linewidth = 0.4, colour = "black"),
      plot.title = element_text(size = 11.5, face = "bold", hjust = 0.5, margin = margin(b = 5)),
      plot.caption = element_text(size = 10.5, face = "bold", hjust = 0.5, margin = margin(t = 7)),
      legend.position = "none",
      plot.margin = margin(5, 7, 0, 7)
    )
}

figure <- (
  make_panel("No CDR-SB", "Outer-fold AUC", "(A)") |
    make_panel("No CDR-SB", "Complete-repeat AUC", "(B)")
) / (
  make_panel("With CDR-SB", "Outer-fold AUC", "(C)") |
    make_panel("With CDR-SB", "Complete-repeat AUC", "(D)")
)

export_publication_figures(
  p = figure,
  figures_dir = figures_dir,
  name = figure_name,
  width = 7.35,
  height = 7.15,
  dpi = 1200
)

cat("Primary AUC distributions exported.\n")
print(distribution %>% group_by(series, level, stage) %>% summarise(n = n(), mean = mean(AUC), .groups = "drop"))
