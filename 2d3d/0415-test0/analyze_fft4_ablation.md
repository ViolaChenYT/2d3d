# Score the FFT4 loss deletions

Run `python analyze_fft4_ablation.py` after [generating the coordinate fields](fft4_loss_ablation.md). The script reads the main fits and the additional 3B seeds. It checks configuration and pose consistency before using the shared evaluator. The optional `--part primary` and `--part seeds` score subsets. Use `--part combine` after scoring both to rebuild the matched tables.

Under `data/fft4_loss_ablation` the script writes primary and seed tables, a joined scores table, paired changes and a ranking by average 3B error reduction. Each coordinate directory also receives sampled CT images, validity masks and, where applicable, mapped cells and annotation errors. Positive paired values indicate improvement when the named component is present. See the [protocol](fft4_loss_ablation.md) for units and limitations.
