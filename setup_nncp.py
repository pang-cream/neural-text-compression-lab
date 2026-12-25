"""Fetch and build the optional NNCP 3.3 binary and its bundled LibNC runtime."""
import argparse
from hashlib import sha256
from pathlib import Path
import subprocess
import tarfile
from urllib.request import urlopen

from online_payload import NNCP

URL = "https://bellard.org/nncp/nncp-2024-06-05.tar.gz"
CHECKSUM = "7b4be2a5871186b82cd5f1c6137a8f6fed0d0c6b2bb281793db1f0be65831119"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tar", type=Path, help="use an existing copy of the upstream distribution")
    parser.add_argument("--arith-only", action="store_true",
                        help="only build arith.o when the NNCP executables are already packaged")
    args = parser.parse_args()
    NNCP.parent.mkdir(parents=True, exist_ok=True)
    path = args.tar or NNCP.parent / URL.split("/")[-1]
    if not args.tar and not path.exists():
        with urlopen(URL, timeout=90) as response:
            data = response.read()
        if sha256(data).hexdigest() != CHECKSUM:
            raise ValueError("Incorrect upstream digest")
        path.write_bytes(data)
    if sha256(path.read_bytes()).hexdigest() != CHECKSUM:
        raise ValueError("Unexpected NNCP release")
    if not NNCP.exists():
        with tarfile.open(path) as archive:
            archive.extractall(NNCP.parent, filter="data")
    subprocess.run(["make", "-C", str(NNCP), "-j4", "arith.o" if args.arith_only else "all"], check=True)


if __name__ == "__main__":
    main()
