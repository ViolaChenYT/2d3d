# run_cohort.py

Use prepared average images and FFT4 starts for paired z100 and FFT4 experiments. Save both 50- and 200-update fields under each section.

Run from this directory in the benchmark environment.

```bash
python run_cohort.py
python run_cohort.py --steps 200 --folder screen200
```

See the [benchmark protocol](benchmark.md) for input conventions, dependencies, parameters, validation and output paths.

## Matched Edge MIND deletion

```bash
python run_cohort.py --steps 200 --folder drop200 --drop-edge
```

With this flag the runner trains one FFT4 field per section. It retains the MSE coefficient of 1 minus the original edge weight, skips the edge loss and leaves the two regularizers and the optimization schedule unchanged. The JSON records the original mixture parameter and the deletion flag. Files are named `no_edge_coords.npy` and `no_edge.json`. Compare with `screen200/fft4` via [multisection.py](multisection.py). The original two-start behavior remains the default.
