# Does bending regularization recover localized stretch?

[Executed notebook](bending_sweep.ipynb) · [Simulation results](data/bending/simulation.csv) · [Xenium results](data/bending/xenium.csv) · [Signed area checks](data/bending/geometry.csv)

## Protocol

Run `python bending_sweep.py` in the project environment from this directory, then run the notebook. The runner expects cropped_img.npy and the prepared 3B and sample_nll_0/1 data with their wide MIND-only FFT shortlists. It generates the extra local control and its own FFT start. Reruns replace the experiment's files under data/bending and figure/bending. The notebook assumes the default settings. Use --help for overrides.

The 28 fits share one initial candidate per dataset, the first-ranked wide FFT pose. This holds pose selection fixed across regularizers. A persistent three-dimensional coordinate MLP uses 50 Adam updates in two blocks, seed 42 and learning rate 0.001. There is no initial image smoothing schedule. The similarity loss is the equally weighted mean of image MIND and warped edge MIND. The CT descriptors are recomputed on the sampled surface. The simulations use CT-derived references, which are processed by the same reference edge code as Xenium. All configurations use a Jacobian coefficient of 2.5 and hinge threshold 0.5.

| Key | Magnitude coefficient after MIND scaling | Bending coefficient |
|---|---:|---:|
| A | 0.000125 | 0 |
| B | 0 | 0 |
| F | 0 | 2.35 |
| C | 0 | 23.51 |
| D | 0 | 235.06 |
| E | 0 | 2350.57 |
| G | 0 | 23505.66 |

For D, after updates 5, 10, 15 and 20 of B on sample 0, compute the ratio of similarity and bending gradient norms over all MLP parameters. Multiply the median ratio by 0.1. The five positive coefficients span four orders of magnitude around this reference. The positive coefficient with lowest mean 3D endpoint error on sample 0 is frozen in selection.json. The other runs on sample 1, the local control and 3B are sensitivity comparisons. The two original simulations share the same volume and rigid base, with distinct distortions. All simulations use the same CT source. There is one seed. No manual label enters the sweep.

## Interpretation

D reduced mean endpoint error from 14.40 to 12.69 voxels on sample 0 and from 11.56 to 9.03 on sample 1 relative to A. B reached 8.88 on sample 1. C was close to D on sample 0 and reached 8.63 on sample 1. The gradient heuristic sets a range, and the comparison gives little support for one precise value.

The local control applies opposing column strains of approximately 32 percent at two centers with Gaussian scale 62 pixels. Inside the two 93-pixel-radius circles, D reached 6.38 voxels compared to 6.24 for A and 7.95 before learning. Its 1st and 99th strain percentiles were about -2.7 and +2.0 percent versus -30.8 and +30.8 percent in the known field. No tested weight recovered the imposed strain. The exact-plane diagnostic follows the true displacement from 0 to 125 percent. The blended similarity decreases from 0.152 at zero to 0.069 at the true deformation. D adds only 0.0017 there. The CT-derived image MIND term provides most of this signal. This control does not establish which loss is most informative for cross-modal registration.

On Xenium, the frozen setting D increased median projected error relative to A. G produced the smallest projected medians but very little strain. These results do not validate G for localized stretch. The 2D marks cannot validate depth. Evaluate the learned field and optimizer on the localized control before changing the default.

## Artifacts

The run name is the dataset (tune, test, local, real) followed by the key above. Each has a training log, per-component trace, final coordinates, fitted rigid grid, residual field, plane metadata and training preview. The notebook writes the comparison CSVs, loss and gradient plots, local control and Xenium figures. The file list is in [files.txt](data/bending/files.txt).
