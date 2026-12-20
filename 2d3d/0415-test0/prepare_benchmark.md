# prepare_benchmark.py

Prepare the rough-aligned reference grids, channel 1 evaluation images and fixed fourth FFT candidates. The script reads the preprocessed arrays and affines in ../0414-inspects/data. It writes inputs and pose metadata under data/benchmark.

Run from this directory in the benchmark environment.

```bash
python prepare_benchmark.py
```

See the [benchmark protocol](benchmark.md) for input conventions, dependencies, parameters, validation and output paths.
