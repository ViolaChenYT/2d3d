<Instructions for code under 0415-test0>

- Follow the [repository reuse guidelines](../../README.md#code-organization-and-execution). Check existing modules and notebooks first. For Xenium and microCT edge detection, reuse `xenium_edges`, `ct_edges`, and `Params` from `semantic_align.py`.

- The absolute path of this folder is ``/n/fs/ragr-data/users/hz7140/multimodal_alignment/2d3d/0415-test0``. All generated figures go to ``figure/``. All generated data dumps go to ``data/``.
- The python executable is located at ``/n/fs/ragr-data/users/hz7140/miniforge3/envs/mm312/bin/python3``.
- All code files need to be idempotent: Running it a second time should not create unintended side effects.
- Always create a ``file_name.md`` alongside the desired ``file_name.py`` that describes what the code is supposed to do in natural language, replicating input prompts if possible.
- For training or experiment scripts, define configurable hyperparameter defaults as module-level constants and also expose them through command-line arguments so they can be overridden without editing code.
- For deformation training, keep manual point and curve annotations for post-training evaluation. They may inform method design. Do not use them, or transforms fitted from them, for initialization, losses, candidate ranking, checkpoint selection or stopping.
- Every generated figure must have a paired, independently runnable Python script and a matching Markdown guide. Include the exact command to regenerate it in the guide and in the response showing the figure. Reuse the script from the notebook. A single script may produce a related set of figures.
- For registration comparisons, show the full section with a clear overlay legend, legible Xenium edges and whole-slide annotated point and curve errors.
