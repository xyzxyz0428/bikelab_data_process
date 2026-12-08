"""Download ONNX models and check file size and SHA256."""

import argparse
import json
import shutil
import urllib.request
from pathlib import Path
from video_io import sha256


def check_models(directory):
    models = json.loads(Path(__file__).with_name("models.json").read_text())
    for item in models:
        path = Path(directory) / item["file"]
        if (
            not path.is_file()
            or path.stat().st_size != item["bytes"]
            or sha256(path) != item["sha256"]
        ):
            raise ValueError(
                f"Model missing or different: {path}. Run download_models.py."
            )
    return models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models", type=Path, default=Path(__file__).with_name("models")
    )
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if not args.check_only:
        args.models.mkdir(parents=True, exist_ok=True)
        for item in json.loads(Path(__file__).with_name("models.json").read_text()):
            dest = args.models / item["file"]
            if dest.exists():
                if (
                    dest.stat().st_size != item["bytes"]
                    or sha256(dest) != item["sha256"]
                ):
                    raise ValueError(f"Refusing to overwrite {dest}")
                continue
            temp = dest.with_suffix(".download")
            try:
                request = urllib.request.Request(
                    item["source_url"],
                    headers={"User-Agent": "BikeLab-reproducibility/1.0"},
                )
                with urllib.request.urlopen(request, timeout=60) as source, temp.open(
                    "wb"
                ) as target:
                    shutil.copyfileobj(source, target)
                if (
                    temp.stat().st_size != item["bytes"]
                    or sha256(temp) != item["sha256"]
                ):
                    raise ValueError(f"Model verification failed: {dest.name}")
                temp.replace(dest)
            finally:
                temp.unlink(missing_ok=True)
    check_models(args.models)
    print("All four model files match models.json")


if __name__ == "__main__":
    main()
