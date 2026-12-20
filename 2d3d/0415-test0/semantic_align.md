# Tissue masks and edges

`semantic_align.py` provides Xenium density normalization, ridge detection,
CT Canny edges and tissue masks. [Edge MIND](edge_mind.md) uses Xenium ridge
responses for training. [Scoring](eval_coords.md) uses hard edges from both
images. To refresh the 3B scores and sampled images from the saved fields, run

```bash
python eval_coords.py --cases 0040243-3B --methods ours
```

The subset table goes to `data/benchmark/subset.csv`.
