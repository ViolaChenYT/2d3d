# Full-resolution replication of the Edge MIND experiment

The question is whether the effect on 0040243-3B extends to 1A, 2A, 3A, 5B, 6B and 7B in the same series. The labels occur twice in the dataset. Keep the series prefix to prevent accidentally pooling different brains. The six sections were specified before scoring. Keep 3B separate as a development case.

Run in this directory after [benchmark preparation](benchmark.md). The [single-section study](fft4_loss_ablation.md) provides the 3B reference fields. The direct rerun commands in the cos429 environment are

```bash
python fft4_loss_ablation.py --cases 0040243-3B --arms fft full unit_mse no_edge
python fit_sections.py
python multisection.py --suite focus
```

The main run used three processes with the following disjoint case lists to reduce elapsed time. They implement the same six cases as the default.

```bash
python fit_sections.py --cases 0040243-1A 0040243-2A
python fit_sections.py --cases 0040243-3A 0040243-5B
python fit_sections.py --cases 0040243-6B 0040243-7B
```

The wrapper calls the original ablation runner with fresh fits. It never selects a winner using the scores. Each case gets its own candidate 4 from the saved MIND-only FFT search, using the same rough preprocessing as the historical case. The default arms are the rigid plane, full blend, unit MSE and fixed-weight MSE. A rigid plane requires no updates. All three refinements start with zero output displacement and the same seeded network. Both MSE controls retain the two deformation penalties.

Use `--cases` and `--arms` for subsets. The runner exposes `--seed 42 --threads 3 --steps 200 --lr 0.001 --edge 0.7 --stride 8 --jac 2.5 --bend 1`. The fields and JSON provenance live in `data/fft4_loss_ablation/<case>/`. Alternative seeds go under `seed_<seed>/`. Changing other settings with the same seed replaces that seed's case files. The main evaluation verifies default metadata. See [multisection.md](multisection.md) for the statistical comparisons.
