"""Download the publisher's PaySim v2 dataset and verify the exact training CSV."""
import argparse
import os
from pathlib import Path
import shutil
import ssl
import tempfile
import urllib.request
import zipfile

from scripts.train import sha256_file
from fraud.training import EXPECTED_CSV_SHA256

URL = "https://www.kaggle.com/api/v1/datasets/download/ealaxi/paysim1?datasetVersionNumber=2"
CSV_NAME = "PS_20174392719_1491204439457_log.csv"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/paysim.csv"))
    args = parser.parse_args()
    if args.output.exists():
        if sha256_file(args.output) == EXPECTED_CSV_SHA256:
            print("Verified existing CSV:", args.output)
            return
        raise SystemExit("Output already exists with different contents; choose another --output path.")
    print("Downloading ~178 MiB; requires ~650 MiB temporary disk space. See data/README.md for attribution.", flush=True)
    context = ssl.create_default_context(cafile=os.environ.get("SSL_CERT_FILE"))
    with tempfile.TemporaryDirectory() as directory:
        archive = Path(directory) / "paysim.zip"
        with urllib.request.urlopen(URL, context=context, timeout=120) as response, archive.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        with zipfile.ZipFile(archive) as zipped:
            # Read one known member rather than extracting arbitrary archive paths.
            with zipped.open(CSV_NAME) as source, (Path(directory) / "paysim.csv").open("wb") as target:
                shutil.copyfileobj(source, target)
        candidate = Path(directory) / "paysim.csv"
        if sha256_file(candidate) != EXPECTED_CSV_SHA256:
            raise SystemExit("Dataset checksum mismatch; no output file was written.")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(candidate, args.output)
    print("Verified:", args.output)


if __name__ == "__main__":
    main()
