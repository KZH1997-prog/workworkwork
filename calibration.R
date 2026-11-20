args <- commandArgs(trailingOnly=TRUE)
Sys.setlocale("LC_CTYPE", "C.UTF-8")
root <- args[1]
library(ggplot2)
palette <- c(XGB="#0072B2", Ridge="#D55E00", Elastic="#009E73")
labels <- c(XGB="XGBoost", Ridge="Ridge", Elastic="Elastic net")
cal <- read.csv(file.path(root, "results/binary_csf/calibration.csv"))
stopifnot(nrow(cal) == 12, all(is.finite(cal$p)), all(is.finite(cal$y)))
cal$algorithm <- factor(cal$algorithm, levels=names(palette))
axis_limit <- max(.5, ceiling(10 * max(cal$p, cal$y)) / 10)
g <- ggplot(cal, aes(p, y, color=algorithm)) +
  geom_abline(slope=1, intercept=0, color="grey50", linetype="dashed", linewidth=.4) +
  geom_line(linewidth=.7) + geom_point(size=2.2) +
  scale_color_manual(values=palette, labels=labels) +
  scale_x_continuous(breaks=seq(0,1,.1)) +
  scale_y_continuous(breaks=seq(0,1,.1)) +
  coord_equal(xlim=c(0, axis_limit), ylim=c(0, axis_limit)) +
  labs(x="Mean predicted probability", y="Observed label proportion") +
  theme_classic(base_family="Times New Roman", base_size=13) +
  theme(axis.title=element_text(size=14), axis.text=element_text(size=12),
        legend.text=element_text(size=12), legend.title=element_blank(),
        legend.position="bottom", plot.margin=margin(5,7,5,7))
out <- file.path(root, "figures")
dir.create(file.path(out, "TIFF"), recursive=TRUE, showWarnings=FALSE)
dir.create(file.path(out, "preview"), showWarnings=FALSE)
name <- "Figure_binary_calibration"
svglite::svglite(file.path(out, paste0(name, ".svg")), width=4.7, height=4.7)
print(g)
dev.off()
ragg::agg_tiff(file.path(out, "TIFF", paste0(name, ".tiff")), width=4.7, height=4.7,
              units="in", res=1200, compression="lzw", background="white")
print(g)
dev.off()
ragg::agg_png(file.path(out, "preview", paste0(name, ".png")), width=4.7, height=4.7, units="in", res=160)
print(g)
dev.off()
