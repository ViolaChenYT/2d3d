"""Git clean filter. Keep notebook results in the working copy only."""
import json
import sys

notebook = json.load(sys.stdin)
notebook.get("metadata", {}).pop("widgets", None)
for cell in notebook["cells"]:
    if cell["cell_type"] == "code":
        cell["outputs"] = []
        cell["execution_count"] = None
json.dump(notebook, sys.stdout, ensure_ascii=False, indent=1)
print()
