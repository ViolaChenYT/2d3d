<Instructions for code under 0415-test0>


- The absolute path of this folder is ``/n/fs/ragr-data/users/hz7140/multimodal_alignment/2d3d/0415-test0``. All generated figures go to ``figure/``. All generated data dumps go to ``data/``.
- The python executable is located at ``/n/fs/ragr-data/users/hz7140/miniforge3/envs/mm312/bin/python3``.
- All code files need to be idempotent: Running it a second time should not create unintended side effects.
- Always create a ``file_name.md`` alongside the desired ``file_name.py`` that describes what the code is supposed to do in natural language, replicating input prompts if possible.
- For training or experiment scripts, define configurable hyperparameter defaults as module-level constants and also expose them through command-line arguments so they can be overridden without editing code.
