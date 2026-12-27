# Run with Rscript after installing ESTIMATE 1.0.13.
stopifnot(as.character(packageVersion("estimate")) == "1.0.13")
data("SI_geneset", package = "estimate")
stopifnot(nrow(SI_geneset) == 2L)
path <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
out <- file.path(dirname(normalizePath(path)), "sources")
dir.create(out, showWarnings = FALSE)
tab <- as.data.frame(SI_geneset, stringsAsFactors = FALSE)
if (ncol(tab) == 141L) tab <- cbind(signature = rownames(tab), tab)
stopifnot(ncol(tab) == 142L)
write.table(tab, file.path(out, "ESTIMATE_SI_geneset.tsv"), sep = "\t",
            row.names = FALSE, quote = FALSE)
