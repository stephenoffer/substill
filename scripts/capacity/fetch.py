"""Extract the measurements a lab.sh `emit` stage printed into an Anyscale job's log.

anyscale job logs --id <job> > job.log
python scripts/capacity/fetch.py job.log <tag> <destination-dir>
"""

import base64
import io
import sys
import tarfile
from pathlib import Path


def main(log, tag, dest):
    lines = Path(log).read_text().splitlines()
    begin, end = f"=====BEGIN-CAPACITY-{tag}=====", f"=====END-CAPACITY-{tag}====="
    # Log lines may carry a prefix; the payload is the 76-column tail of each line.
    first = next(i for i, x in enumerate(lines) if x.endswith(begin))
    last = next(i for i, x in enumerate(lines) if x.endswith(end))
    payload = "".join(x.split()[-1] for x in lines[first + 1 : last] if x.strip())
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(payload)), mode="r:gz") as tar:
        tar.extractall(dest, filter="data")
    print("extracted to", dest)


if __name__ == "__main__":
    main(*sys.argv[1:4])
