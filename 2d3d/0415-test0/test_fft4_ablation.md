# Check the post-FFT ablation

After scoring the study, run `python test_fft4_ablation.py` in this directory. The tests check the matched loss weights, input field correspondence with the original four M-series fits, reproduction of the aggregate ranking from the 14 individual projected errors, and the starting-plane versus refinement error breakdown. They read the [study outputs](fft4_loss_ablation.md) and do not write experiment files.
