"""Print phase 1's comparison: quality kept by each method, and its gap to substill, per model.

python -m experiments.topology.summarize experiments/topology/results/*.json
"""

import json
import sys
from collections import defaultdict
from pathlib import Path


def main(paths):
    """Merge every result file per model, then print one table per model."""
    by_model = defaultdict(dict)
    for path in paths:
        d = json.loads(Path(path).read_text())
        for r in d["runs"]:
            key = (r["method"], r["sparsity"], r["pattern"])
            if key in by_model[d["model"]]:  # a second job's identical run: it measures noise
                key = (r["method"] + " (rerun)", r["sparsity"], r["pattern"])
            by_model[d["model"]][key] = r
    for model, runs in by_model.items():
        cuts = sorted({(s, p) for _, s, p in runs}, key=lambda c: (c[1] != "unstructured", c[0]))
        methods = list(dict.fromkeys(m for m, _, _ in runs))
        print(f"\n{model}: quality kept (WikiText-2 perplexity), and points against substill\n")
        print(
            "| Method | "
            + " | ".join(f"{s:.0%}" if p == "unstructured" else p for s, p in cuts)
            + " |"
        )
        print("|---|" + "---:|" * len(cuts))
        for m in methods:
            cells = []
            for s, p in cuts:
                r, base = runs.get((m, s, p)), runs.get(("substill", s, p))
                if r is None:
                    cells.append("")
                    continue
                gap = (
                    ""
                    if m == "substill" or base is None
                    else f", {100 * (r['quality'] - base['quality']):+.1f}"
                )
                cells.append(f"{r['quality']:.1%} ({r['wikitext2_ppl']:.1f}){gap}")
            print(f"| {m} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main(sys.argv[1:])
