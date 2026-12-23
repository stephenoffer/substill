"""Merge the per-arm `vla.json` files from `vla_compress.py` jobs and compare the arms.

Each comparison is the kit's paired episode bootstrap (`recover/analyze.paired`) of the
candidate's error against the control's, per frame set and metric.

    python vla_compare.py <kit> <out.json> vla_base/next/vla.json vla-multi/next/vla.json ...
"""

import json
import sys
from pathlib import Path

PAIRS = [  # (candidate, control)
    ("recovered_multi", "halved_energy_refit"),
    ("recovered_multi", "recovered_single"),
    ("recovered_multi", "recovered_random"),
    ("halved_energy_refit", "halved_energy_no_refit"),
    ("recovered_single", "halved_energy_refit"),
]


def main(kit, out, *paths):
    sys.path.insert(0, str(Path(kit) / "recover"))
    from analyze import paired

    arms = {}
    for p in paths:
        arms.update(json.loads(Path(p).read_text())["arms"])
    comparisons = {}
    for cand, ctrl in PAIRS:
        if cand not in arms or ctrl not in arms:
            continue
        for s in ("test", "late"):
            for m in ("mse", "first", "prefix10"):
                r = paired(arms[ctrl][s]["teacher"][m], arms[cand][s]["teacher"][m])
                comparisons[f"{cand}_over_{ctrl}/{s}/{m}"] = r
            r = paired(arms[ctrl][s]["demo"]["mse"], arms[cand][s]["demo"]["mse"])
            comparisons[f"{cand}_over_{ctrl}/{s}/demo_mse"] = r
    for key, r in comparisons.items():
        print(f"{key:60s} {r['reduction']:+7.2f}% [{r['ci'][0]:+.1f}, {r['ci'][1]:+.1f}]")
    Path(out).write_text(json.dumps({"arms": arms, "comparisons": comparisons}))


if __name__ == "__main__":
    main(*sys.argv[1:])
