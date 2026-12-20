# network.py

## Purpose

`network.py` defines `DisplacementField3D`, a coordinate-MLP that ingests
normalized `(h, w)` query positions and outputs residual 3D coordinates
`(drow, dcol, ddepth)`.

These residuals are added to the rigid baseline plane fitted in the current
alternation block:

    R(h, w) = G(h, w) + D(h, w)

## Architecture

```
Linear(2 -> 64) -> ReLU -> Linear(64 -> 64) -> ReLU -> Linear(64 -> 64) -> ReLU -> Linear(64 -> 3)
```

No activation is applied on the final layer.

When `zero_init_output=True`, the final linear layer is initialized to exact
zeros so a fresh model starts from the zero-residual field.

## Usage

```python
from network import DisplacementField3D

net = DisplacementField3D(hidden_list=[64, 64, 64], zero_init_output=True)
residuals = net(grid_batch)   # (H*W, 3)
```
