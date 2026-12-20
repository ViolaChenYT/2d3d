# eval_coords.py

Read dense query-to-volume registrations. Export evaluation CSVs, resampled CT images, masks, cell coordinates and 3B landmark errors. The --targets option takes independent TIFF landmark pairs.

Run from this directory in the benchmark environment.

```bash
python eval_coords.py
python eval_coords.py --suite screen
python eval_coords.py --suite screen200
```

See the [benchmark protocol](benchmark.md) for input conventions, dependencies, parameters, validation and output paths.

For a separate experiment with the same inputs, pass `field_root` to `evaluate`. It reads coordinates and writes scored images, masks, marks and cell maps under that directory. Benchmark inputs and the original score tables remain unchanged.
