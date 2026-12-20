# End-to-end registration on 0040243-3B

[Chart PDF](figure/benchmark/3B_end_to_end.pdf) · [Table PDF](figure/benchmark/3B_methods.pdf) · [LaTeX source](data/benchmark/3B_methods.tex) · [Overlays](figure/benchmark/3B_end_overlays.png)

## Suggested caption

Projected registration error on Xenium development section 0040243-3B in pixels, lower is better. Each method uses its own registration procedure on the same roughly aligned image and CT crop. Only our pipeline uses FFT search. The score averages the mean distance over seven point pairs and the mean symmetric distance over seven curve pairs on the annotated CT plane. Bold denotes the lowest error per column.

The full pipeline uses the historical fourth FFT candidate. The comparison starts after rough affine preprocessing at TIFF depth 500. It measures in-plane agreement on one section. The histo2mri trial used 4× subsampling and automatic masks. SliVo returned a plane without an in-plane mapping and is excluded from this score. See [trial details](slice_trial.md) and [protocol](benchmark.md).

## Regeneration

From 0415-test0 run `MPLBACKEND=Agg python paper_3b.py` with Matplotlib, pdflatex (standalone and booktabs) and pdftoppm. The generator reads data/benchmark/core.csv, data/slice_tools/3B_4/results.csv and the saved CT samples, masks and edges. Use booktabs for the LaTeX table.
