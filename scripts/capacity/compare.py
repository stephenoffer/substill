"""Compare a reproduced capacity-lab results.json with the kit's shipped copy.

Prints every comparison whose point estimate moved by more than 0.5 percentage points
or whose 95% interval changed sides of zero, then a one-line summary.

    python compare.py reproduced/results.json kit/results.json
"""

import json
import sys
from pathlib import Path


def leaves(node, path=()):
    """Yield (path, stats) for every paired comparison in a results tree."""
    if isinstance(node, dict) and "reduction" in node and "ci" in node:
        yield path, node
    elif isinstance(node, dict):
        for key, value in node.items():
            yield from leaves(value, (*path, key))


def side(ci):
    return "above" if ci[0] > 0 else "below" if ci[1] < 0 else "spans"


def main(new_path, old_path):
    new = dict(leaves(json.loads(Path(new_path).read_text())))
    old = dict(leaves(json.loads(Path(old_path).read_text())))
    missing = sorted(set(old) - set(new))
    moved = flipped = 0
    worst = 0.0
    for key in sorted(set(old) & set(new)):
        a, b = old[key], new[key]
        shift = b["reduction"] - a["reduction"]
        worst = max(worst, abs(shift))
        if side(a["ci"]) != side(b["ci"]):
            flipped += 1
        if abs(shift) > 0.5 or side(a["ci"]) != side(b["ci"]):
            moved += 1
            print(
                "/".join(key),
                f"shipped {a['reduction']:.2f} {side(a['ci'])}",
                f"reproduced {b['reduction']:.2f} {side(b['ci'])}",
            )
    print(
        f"compared {len(set(old) & set(new))} comparisons; {moved} moved >0.5 points or "
        f"changed interval side ({flipped} side changes); largest shift {worst:.3f} points; "
        f"{len(missing)} missing from the reproduction"
    )


if __name__ == "__main__":
    main(*sys.argv[1:3])
