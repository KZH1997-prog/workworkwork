args <- commandArgs(trailingOnly=TRUE)
Sys.setlocale("LC_CTYPE", "C.UTF-8")
root <- args[1]
library(ggplot2)

d <- read.csv(file.path(root, "results/binary_csf/shap_importance.csv"))
labels <- c(Age="Age", Gender="Sex", Education="Education", APOE4="APOE ε4 dose",
            CVDHis="Cardiovascular disease", HPHis="Hypertension", DMHis="Diabetes",
            HLHis="Hyperlipidemia", Alcohol="Alcohol history", Smoking="Smoking history",
            Race="Race", Marriage="Marital status", MMSE="MMSE", CDRSB="CDR-SB",
            CDGLOBAL="CDR-Global", PHS="PHS", Hippocampus_icv="Hippocampal volume / ICV",
            Entorhinal_icv="Entorhinal volume / ICV", Fusiform_icv="Fusiform volume / ICV",
            IntracranialVolume="Intracranial volume", GrayMatterVolume="Total gray matter volume",
            VentricularVolume="Ventricular volume", PlasmaNFL="Plasma NfL",
            PlasmaPTAU181="Plasma p-tau181", NFLratioPTAU181="Plasma NfL / p-tau181",
            CSFAbeta42="CSF Aβ42", CSFAbeta40="CSF Aβ40", CSFAbeta42ratio40="CSF Aβ42/Aβ40")
stopifnot(setequal(unique(d$feature), names(labels)), all(d$mean_abs_shap >= 0))
limit <- max(pretty(c(0, max(d$mean_abs_shap))))
panel <- function(name) {
  rows <- d[d$model == name, ]
  rows <- rows[order(-rows$mean_abs_shap), ]
  is_csf <- startsWith(rows$feature, "CSF")
  rows <- rows[rank(-rows$mean_abs_shap, ties.method="first") <= 10 | is_csf, ]
  rows$feature_label <- factor(labels[rows$feature], levels=rev(labels[rows$feature]))
  ggplot(rows, aes(mean_abs_shap, feature_label, fill=startsWith(feature, "CSF"))) +
    geom_col(width=.66, show.legend=FALSE) +
    scale_fill_manual(values=c("FALSE"="#0072B2", "TRUE"="#D55E00")) +
    scale_x_continuous(limits=c(0, limit), expand=expansion(mult=c(0,.025))) +
    labs(x="Mean absolute SHAP value", y=NULL) +
    theme_classic(base_family="Times New Roman", base_size=13) +
    theme(axis.title.x=element_text(size=14), axis.text=element_text(size=12, color="black"),
          axis.ticks.y=element_blank(), plot.margin=margin(5,9,1,6))
}
a <- panel("M6")
b <- panel("M6-CSF")
draw <- function() {
  grid::grid.newpage()
  heights <- grid::unit.c(grid::unit(1, "null"), grid::unit(20, "pt"))
  grid::pushViewport(grid::viewport(layout=grid::grid.layout(2, 2, heights=heights)))
  print(a, vp=grid::viewport(layout.pos.row=1, layout.pos.col=1))
  print(b, vp=grid::viewport(layout.pos.row=1, layout.pos.col=2))
  for (i in seq_along(c("(A)", "(B)"))) {
    grid::grid.text(c("(A)", "(B)")[i],
                    gp=grid::gpar(fontfamily="Times New Roman", fontsize=14),
                    vp=grid::viewport(layout.pos.row=2, layout.pos.col=i))
  }
  grid::popViewport()
}
out <- file.path(root, "figures")
dir.create(file.path(out, "TIFF"), recursive=TRUE, showWarnings=FALSE)
dir.create(file.path(out, "preview"), showWarnings=FALSE)
name <- "Figure_binary_SHAP"
svglite::svglite(file.path(out, paste0(name, ".svg")), width=8.4, height=4.45)
draw()
dev.off()
ragg::agg_tiff(file.path(out, "TIFF", paste0(name, ".tiff")), width=8.4, height=4.45,
              units="in", res=1200, compression="lzw", background="white")
draw()
dev.off()
ragg::agg_png(file.path(out, "preview", paste0(name, ".png")), width=8.4, height=4.45, units="in", res=145)
draw()
dev.off()
