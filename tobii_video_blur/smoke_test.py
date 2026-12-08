"""Synthetic VFR inference/replay test. No dataset images are used."""

import argparse
import csv
import gzip
import json
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path
import av
import numpy as np
from video_io import SoftwareWriter, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models", type=Path, default=Path(__file__).with_name("models")
    )
    args = parser.parse_args()
    script = Path(__file__).with_name("run.py")
    with tempfile.TemporaryDirectory(prefix="tobii-blur-test-") as name:
        root = Path(name)
        source = root / "synthetic.mp4"
        tb = Fraction(1, 1000)
        writer = SoftwareWriter(source, 320, 180, tb, 25)
        rng = np.random.default_rng(42)
        pts = 0
        timestamps = []
        for index in range(24):
            image = rng.integers(0, 256, (180, 320, 3), dtype=np.uint8)
            image[50:100, 100:160] = np.tile(
                np.arange(60, dtype=np.uint8)[None, :, None] * 4, (50, 1, 3)
            )
            writer.push(image, pts)
            timestamps.append(pts)
            pts += 40 if index % 2 == 0 else 80
        writer.close()
        source_hash = sha256(source)
        manual = root / "manual.json"
        manual.write_text(
            json.dumps(
                {
                    "source_sha256": source_hash,
                    "masks": [
                        {
                            "issue_id": "M1",
                            "kind": "face",
                            "start_s": 0.1,
                            "end_s": 0.6,
                            "keyframes": [
                                {"time_s": 0.1, "box": [100, 50, 160, 100]},
                                {"time_s": 0.6, "box": [105, 50, 165, 100]},
                            ],
                        }
                    ],
                }
            )
        )
        first = root / "inference"
        replay = root / "replay"
        common = [sys.executable, str(script), "--input", str(source)]
        subprocess.run(
            common
            + [
                "--output-dir",
                str(first),
                "--models",
                str(args.models),
                "--manual-json",
                str(manual),
            ],
            check=True,
        )
        subprocess.run(
            common + ["--output-dir", str(replay), "--replay-from", str(first)],
            check=True,
        )
        with gzip.open(first / "masks.csv.gz", "rt") as stream:
            a = list(csv.DictReader(stream))
        with gzip.open(replay / "masks.csv.gz", "rt") as stream:
            b = list(csv.DictReader(stream))
        assert a == b and any(row["issue_id"] == "M1" for row in a)
        with av.open(str(first / "scenevideo_blurred.mp4")) as stream:
            frames = list(stream.decode(video=0))
            assert [frame.pts * frame.time_base for frame in frames] == [
                p * tb for p in timestamps
            ]
            decoded = [frame.to_ndarray(format="bgr24") for frame in frames]
        with av.open(str(replay / "scenevideo_blurred.mp4")) as stream:
            other = [
                frame.to_ndarray(format="bgr24") for frame in stream.decode(video=0)
            ]
        assert len(decoded) == len(other) == 24 and all(
            np.array_equal(a, b) for a, b in zip(decoded, other)
        )
        assert sha256(source) == source_hash
        with av.open(str(source)) as stream:
            native = [
                frame.to_ndarray(format="bgr24") for frame in stream.decode(video=0)
            ]
        assert any(
            not np.array_equal(a[50:100, 100:160], b[50:100, 100:160])
            for a, b in zip(native, decoded)
        )
        selected = root / "selected"
        subprocess.run(
            common
            + [
                "--output-dir",
                str(selected),
                "--models",
                str(args.models),
                "--start-ns",
                "200000000",
                "--end-ns",
                "700000000",
            ],
            check=True,
        )
        expected = [p for p in timestamps if 200 <= p < 700]
        with av.open(str(selected / "scenevideo_blurred.mp4")) as stream:
            assert [
                frame.pts * frame.time_base for frame in stream.decode(video=0)
            ] == [(p - expected[0]) * tb for p in expected]
        single = root / "single"
        subprocess.run(
            common
            + [
                "--output-dir",
                str(single),
                "--models",
                str(args.models),
                "--start-ns",
                "240000000",
                "--end-ns",
                "241000000",
            ],
            check=True,
        )
        assert json.loads((single / "run.json").read_text())["frames"] == 1
        result = subprocess.run(
            common + ["--output-dir", str(first)], capture_output=True, text=True
        )
        assert result.returncode != 0 and "must be new" in result.stderr
        saved = json.loads((first / "run.json").read_text())
        saved["source_sha256"] = "0" * 64
        (first / "run.json").write_text(json.dumps(saved))
        result = subprocess.run(
            common
            + ["--output-dir", str(root / "wrong_source"), "--replay-from", str(first)],
            capture_output=True,
            text=True,
        )
        assert result.returncode != 0 and "different source video" in result.stderr
        saved["source_sha256"] = source_hash
        (first / "run.json").write_text(json.dumps(saved))
        with (first / "masks.csv.gz").open("ab") as stream:
            stream.write(b"changed")
        result = subprocess.run(
            common
            + [
                "--output-dir",
                str(root / "changed_masks"),
                "--replay-from",
                str(first),
            ],
            capture_output=True,
            text=True,
        )
        assert result.returncode != 0 and "mask checksum mismatch" in result.stderr
        assert sha256(source) == source_hash
        print(
            "PASS: CPU inference, manual masking, pixel-identical replay, 24 VFR timestamps, interval selection, single-frame input, source integrity, overwrite refusal and mask checksums"
        )


if __name__ == "__main__":
    main()
