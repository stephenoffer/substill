"""Pull a sweep's result JSON out of its Anyscale job log.

python scripts/junk/fetch.py <job id> <tag> docs/results/junk/<tag>.json
"""

import base64
import gzip
import os
import subprocess
import sys
from pathlib import Path


def main(job, tag, dest):
    log = subprocess.run(
        [
            os.environ.get("ANYSCALE_CLI", os.path.expanduser("~/.local/bin/anyscale")),
            "job",
            "logs",
            "--id",
            job,
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    begin, end = f"=====BEGIN-JUNK-{tag}=====", f"=====END-JUNK-{tag}====="
    first = next(i for i, x in enumerate(log) if x.endswith(begin))
    last = next(i for i, x in enumerate(log) if x.endswith(end))
    payload = "".join(x.split()[-1] for x in log[first + 1 : last] if x.strip())
    Path(dest).parent.mkdir(parents=True, exist_ok=True)
    Path(dest).write_bytes(gzip.decompress(base64.b64decode(payload)))
    print("wrote", dest)


if __name__ == "__main__":
    main(*sys.argv[1:4])
