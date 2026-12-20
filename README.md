# 2d3d

## Xenium to microCT registration

Start with the [annotated methods](2d3d/0415-test0/registration_methods.pdf)
or the [evaluation report](2d3d/0415-test0/evaluation_report.md).
The reference fit uses the fourth candidate from the wide MIND-only FFT search
and a 3D displacement network. It combines 70% warped Edge MIND with 30%
standardized MSE, plus Jacobian and bending penalties.

**Main 3B run.** [Input loading](2d3d/0415-test0/prepare_benchmark.py#L72)
selects `candidate_poses[3]`. [The training loop](2d3d/0415-test0/run_benchmark.py#L23)
keeps that rigid plane fixed and learns a displacement for 200 updates.
The [top-five pose study](2d3d/0415-test0/top5_pose.md) ends at a rigid pose.
The [simulation checkpoint study](2d3d/0415-test0/bootstrap_updated.md)
starts at fixed depth 250. Both produce separate figures.

The [LaTeX source](2d3d/0415-test0/registration_methods.tex) includes grey
code notes by default. Its first lines give the paper-only build command.

| Task | Entry point |
| --- | --- |
| Prepare sections and the CT crop | [Input preparation](2d3d/0414-inspects/prepare_xenium_train_input.md) |
| Estimate the plane and fit the surface | [Pose search](2d3d/0415-test0/estimate_initial_pose.md) and [training](2d3d/0415-test0/train.md) |
| Compare with external methods and simulations | [Benchmark](2d3d/0415-test0/benchmark.md) |
| Evaluate the loss and its components | [Ablations](2d3d/0415-test0/fft4_loss_ablation.md) and [Edge MIND comparison](2d3d/0415-test0/edge_mind_contribution.md) |
| Compare sections and training budgets | [Multi-section evaluation](2d3d/0415-test0/multisection.md) |

With the local data and the `cos429` environment, check the saved fits and
rebuild the report from the repository root.

```bash
cd 2d3d/0415-test0
python -m unittest test_benchmark test_bending test_fft4_ablation
MPLBACKEND=Agg python evaluation_report.py
```

Raw data live in `3d_bee_brains/`. Prepared inputs, saved fields and figures
stay local. The [archive](2d3d/legacy/README.md) holds earlier experiments.
The active workflow runs independently of it.

## Code organization and execution

- **Reuse existing code whenever possible.** Search modules, scripts, and notebooks before implementing a feature. Import or extend existing functions and reuse their defaults. If the only implementation lives in a notebook, extract it into a shared module and update both callers. Verify that existing results are preserved when refactoring.
- **Group by task.** Keep related code, documentation, and run scripts together in a descriptive folder. Add a date when the order of experiments matters.
- **Give each script one job.** Name it after the action it performs, such as `prepare_data.py`. Move shared logic into importable modules.
- **Document beside the code.** Pair each script with a matching file like `prepare_data.md`. Include its purpose, inputs, outputs, and a working command.
- **Make common runs easy.** Define defaults in one place and expose them as command-line options. Save frequently used commands in a small launcher that resolves paths relative to itself and accepts overrides.
- **Keep exploration reproducible.** Use notebooks for exploration and visualization. Move repeatable steps into scripts that run independently of notebook state.
- **Make reruns safe.** Separate generated files from source code and raw inputs. Use predictable output paths and avoid duplicating results or overwriting unrelated runs.
