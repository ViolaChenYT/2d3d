# What does Edge MIND add to intensity matching?

[Consolidated evaluation](evaluation_report.md) · [Full report with figures](evaluation_report.html) · [Executed summary notebook](evaluation_report.ipynb)

[Multi-section follow-up](multisection.ipynb) · [Protocol and paired results for six new sections and the 30-section screen](multisection.md)

See section 7 of the [executed ablation notebook](fft4_loss_ablation.ipynb), the [whole-slide comparison](figure/fft4_loss_ablation/edge_comparison.png) and [per-annotation map](figure/fft4_loss_ablation/edge_locations.png). This exploratory follow-up adds two standard MSE fits to the [original 58-row study](fft4_loss_ablation.md). Its tables contain nine fits in total, seven reused and two new. The original ranking table is unchanged.

## Matched comparisons

For 0040243-3B, compare the 70% warped Edge MIND and 30% z-scored MSE blend with two controls. Hold the FFT4 pose, network, update schedule, Jacobian barrier and bending penalty fixed. Each triplet shares a seed and uses the full 900 × 600 grid. Use the final iterate at 200 steps. Do not use annotations for fitting, stopping or choosing a seed.

* **Practical replacement.** Standard MSE has coefficient 1.00. Switching to the blend changes both data coefficients. This tests whether changing the objective improves the fit. The combined projected error drops from 35.40 to 32.25 px, an 8.9% reduction from the ratio of the two three-seed means. Gains are 5.80, 2.83 and 0.80 px at seeds 42, 7 and 123. The blend improves 10, 10 and 8 of the 14 pairs, respectively. The average point error drops from 39.14 to 34.56 px and the curve error from 31.65 to 29.94 px.
* **Isolated addition.** Hold the MSE coefficient at 0.30 and add 0.70 Edge MIND. The average reduction is 0.98 px. The seed effects are +6.93, +3.61 and −7.60 px. The difference between the two comparisons is explained by changing the weight of MSE relative to the fixed penalties. The 3.14 px practical gain cannot all be attributed to Edge MIND.
* **Where it helps.** In both comparisons and across all three seeds, P1 and C7 improve while P2 worsens. Against standard MSE, P1 improves by 26.2 px on average and P2 worsens by 20.9 px. The spatial panel shows every pair to avoid highlighting only favorable anatomy. Positive differences mean less error with the blend. Colors saturate at ±25 px. The printed values retain larger changes.
* **Other outcomes.** Edge F1 improves over both controls in each seed, but the metric shares information with training. Compared with standard MSE, mean bending falls by about 57% while the mean fraction of cells below half area rises from 1.32% to 5.22%. Lower bending does not guarantee less compression. These are repeat optimizations on one previously studied section. The seven points and seven curves supply projected distances, without independent 3D depth verification.

## Reproduce

After the baseline [ablation study](fft4_loss_ablation.md), run from this directory in the project environment.

```bash
python fft4_loss_ablation.py --cases 0040243-3B --seed 7 --arms unit_mse
python fft4_loss_ablation.py --cases 0040243-3B --seed 123 --arms unit_mse
python edge_mind_contribution.py
```

The analysis verifies the full fits against saved scores and writes [edge_comparison.csv](data/fft4_loss_ablation/edge_comparison.csv) and [edge_gains.csv](data/fft4_loss_ablation/edge_gains.csv). The former includes error pairs and geometry. The latter contains paired differences including a median of per-pair gains. To refresh the two figures from these tables, run `python edge_mind_contribution.py --plot-only`. The notebook calls the same renderer when rebuilding.
