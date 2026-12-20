# run_benchmark.py

Fit the eight internal conditions on 3B and the three simulations. The default uses the figure archive for 3B MJB and MJ. Add --refit to recompute both. Inputs come from prepare_benchmark.py. Outputs are full-resolution coordinate fields and run metadata.

Run from this directory in the benchmark environment.

```bash
python run_benchmark.py
```

See the [benchmark protocol](benchmark.md) for input conventions, dependencies, parameters, validation and output paths.

The optional Python argument `fit(..., omit_data='edge')` or `omit_data='mse'` supports the [fixed-coefficient loss ablation](fft4_loss_ablation.md). It keeps the surviving coefficient from the mixture. The original benchmark commands still use their original weights.
