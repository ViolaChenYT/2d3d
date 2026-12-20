# Render the two-level search experiment

Run `MPLBACKEND=Agg python report_fft_layers.py` from `0415-test0` after [scoring](score_fft_layers.md). It regenerates all nine figures under `figure/fft_layers/`, exports six tables under `data/fft_layers/`, updates the marked blocks in [fft_layers.md](fft_layers.md) and executes [fft_layers.ipynb](fft_layers.ipynb) using IPython. The notebook imports the same functions and can refresh the figures. The default is `--dpi 125`. Use `--reuse-figures` to rebuild the tables and notebook from existing figures.

The real images show the rank-one result at each stage with the originating prefilter rank. Their rows change only the scoring schedule. The simulations show the MIND-only sequence and quantitative tables cover all schedules. See the guide for the units and scope of each metric.
