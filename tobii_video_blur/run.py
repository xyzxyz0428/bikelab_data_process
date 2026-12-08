"""Blur one available Tobii scene-video interval and verify every output PTS."""

import argparse
import csv
import gzip
import importlib.metadata
import json
import sys
from contextlib import ExitStack
from fractions import Fraction
from pathlib import Path
import cv2
import numpy as np
from masking import exact_blur, validate_masks
from video_io import (
    frame_ledger,
    selected_frames,
    sha256,
    SoftwareWriter,
    verify,
    write_csv,
)

HERE = Path(__file__).resolve().parent
MASK_FIELDS = [
    "output_frame_idx",
    "source_pts",
    "kind",
    "score",
    "anchor_frame",
    "propagation",
    "x1",
    "y1",
    "x2",
    "y2",
    "issue_id",
]


def anchors(ledger):
    times = np.array([int(row["output_time_ns"]) for row in ledger])
    plan = {}
    for j, time_ns in enumerate(range(0, int(times[-1]) + 1, 200_000_000)):
        index = min(int(np.searchsorted(times, time_ns)), len(times) - 1)
        item = plan.setdefault(
            index, dict(frame_idx=index, plate=False, helper=False, tiles=False)
        )
        for key, value in [
            ("plate", j % 2 == 0),
            ("helper", j % 4 == 0),
            ("tiles", j % 8 == 0),
        ]:
            item[key] |= value
    plan.setdefault(
        len(times) - 1, dict(frame_idx=len(times) - 1, helper=False, tiles=False)
    )["plate"] = True
    return [plan[index] for index in sorted(plan)]


def baseline(args, ledger, out):
    from detectors import Detectors, iou

    model = Detectors(0.6, 0.2, 1280, args.models)
    plan = anchors(ledger)
    wanted = {item["frame_idx"]: item for item in plan}
    detections = {}
    with (out / "detections.jsonl").open("w") as stream:
        for index, frame, _ in selected_frames(args.input, args.start_ns, args.end_ns):
            if index not in wanted:
                continue
            item = wanted[index]
            image = frame.to_ndarray(format="bgr24")
            faces = model.faces(image)
            plates = model.plates(image, item["tiles"]) if item["plate"] else []
            extra, _ = (
                model.helpers(image, faces, plates) if item["helper"] else ([], [])
            )
            chosen = []
            for detection in sorted(
                faces + plates + extra,
                key=lambda x: ("geometry" in x["detector"], -x["score"]),
            ):
                if not any(
                    detection["kind"] == other["kind"]
                    and iou(detection["box"], other["box"]) > 0.4
                    for other in chosen
                ):
                    chosen.append(detection)
            record = dict(frame_idx=index, source_pts=frame.pts, detections=chosen)
            stream.write(json.dumps(record) + "\n")
            detections[index] = record
    if set(detections) != set(wanted):
        raise ValueError("Baseline did not cover all requested anchors")
    return plan, detections


def source_bound_replay(folder, source_hash):
    metadata_file = folder / "run.json"
    if not metadata_file.exists():
        metadata_file = folder / "selection.json"
    metadata = json.loads(metadata_file.read_text())
    if metadata["source_sha256"] != source_hash:
        raise ValueError("Replay masks belong to a different source video")
    ledger_file = folder / "frame_timestamps.csv"
    if not ledger_file.exists():
        ledger_file = folder / "frame_timestamps.csv.gz"
    opener = gzip.open if ledger_file.suffix == ".gz" else open
    with opener(ledger_file, "rt", newline="") as stream:
        ledger = list(csv.DictReader(stream))
    if (
        metadata.get("frame_ledger_sha256")
        and sha256(ledger_file) != metadata["frame_ledger_sha256"]
    ):
        raise ValueError("Replay frame ledger checksum mismatch")
    candidates = [
        folder / name
        for name in ["masks.csv.gz", "mask_records.csv", "mask_records.csv.gz"]
    ]
    files = next(([path] for path in candidates if path.exists()), None)
    if files is None:
        files = sorted((folder / "parts").glob("*/masks.csv.gz"))
    if not files:
        raise ValueError("No saved final mask records found")
    for path in files:
        expected = metadata.get("mask_files", {}).get(str(path.relative_to(folder)))
        if expected and sha256(path) != expected:
            raise ValueError("Replay mask checksum mismatch")
    return metadata, ledger, files


def iter_masks(files):
    previous = -1
    for path in files:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", newline="") as stream:
            for record in csv.DictReader(stream):
                index = int(record["output_frame_idx"])
                if index < previous:
                    raise ValueError("Replay masks must be ordered by frame index")
                previous = index
                yield record


def render(
    args, meta, ledger, out, plan=None, detections=None, manual=None, replay_files=None
):
    from detectors import padded

    tb = Fraction(meta["source_time_base"])
    if args.encoder == "nvenc":
        from nvenc_writer import NvencWriter

        writer_class = NvencWriter
    else:
        writer_class = SoftwareWriter
    if replay_files is None:
        from tracking import block_masks

        if args.device == "cuda":
            from gpu_yunet import GpuDenseFace

            dense = GpuDenseFace(0.6, args.models)
        else:
            from dense_cpu import CpuDenseFace

            dense = CpuDenseFace(0.6, args.models)
    video = out / "scenevideo_blurred.mp4"
    writer = writer_class(
        video, meta["width"], meta["height"], tb, meta["source_average_rate"], 23
    )
    count = 0
    with ExitStack() as stack:
        mask_stream = stack.enter_context(
            gzip.open(out / "masks.csv.gz", "wt", newline="")
        )
        mask_writer = csv.DictWriter(mask_stream, fieldnames=MASK_FIELDS)
        mask_writer.writeheader()
        dense_stream = stack.enter_context(
            gzip.open(out / "dense_detections.jsonl.gz", "wt")
        )
        if replay_files is not None:
            saved = iter(iter_masks(replay_files))
            pending = next(saved, None)

        def emit(buffer, last):
            nonlocal count, pending
            tracked = (
                None if replay_files is not None else block_masks(buffer, detections)[0]
            )
            for position, (index, image, pts) in enumerate(
                buffer if last else buffer[:-1]
            ):
                if index != count or pts != int(ledger[index]["source_pts"]):
                    raise ValueError("Source frame sequence changed")
                time_s = float((pts - meta["first_source_pts"]) * tb)
                records = []
                if replay_files is not None:
                    while (
                        pending is not None
                        and int(pending["output_frame_idx"]) == index
                    ):
                        if int(pending["source_pts"]) != pts:
                            raise ValueError("Replay mask PTS mismatch")
                        records.append(
                            {key: pending.get(key, "") for key in MASK_FIELDS}
                        )
                        pending = next(saved, None)
                    if pending is not None and int(pending["output_frame_idx"]) < index:
                        raise ValueError("Unconsumed replay mask")
                else:
                    for detection in tracked[position]:
                        box = padded(
                            detection["box"],
                            meta["width"],
                            meta["height"],
                            detection["kind"],
                        )
                        records.append(
                            dict(
                                output_frame_idx=index,
                                source_pts=pts,
                                kind=detection["kind"],
                                score=detection["score"],
                                anchor_frame=detection["anchor_frame"],
                                propagation=detection["direction"]
                                + ":"
                                + detection["detector"],
                                **dict(zip(["x1", "y1", "x2", "y2"], map(int, box))),
                                issue_id="",
                            )
                        )
                    found = dense.detect(image)
                    dense_stream.write(
                        json.dumps(
                            dict(frame_idx=index, source_pts=pts, detections=found)
                        )
                        + "\n"
                    )
                    for detection in found:
                        box = padded(
                            detection["box"], meta["width"], meta["height"], "face"
                        )
                        records.append(
                            dict(
                                output_frame_idx=index,
                                source_pts=pts,
                                kind="face",
                                score=detection["score"],
                                anchor_frame=index,
                                propagation="dense_direct_same_frame",
                                **dict(zip(["x1", "y1", "x2", "y2"], map(int, box))),
                                issue_id="",
                            )
                        )
                    for event in manual or []:
                        if event["start_s"] <= time_s <= event["end_s"]:
                            times = [key["time_s"] for key in event["keyframes"]]
                            coordinates = np.array(
                                [key["box"] for key in event["keyframes"]]
                            )
                            box = np.rint(
                                [
                                    np.interp(time_s, times, coordinates[:, j])
                                    for j in range(4)
                                ]
                            ).astype(int)
                            records.append(
                                dict(
                                    output_frame_idx=index,
                                    source_pts=pts,
                                    kind=event["kind"],
                                    score=1,
                                    anchor_frame=index,
                                    propagation="manual_keyframes",
                                    **dict(
                                        zip(["x1", "y1", "x2", "y2"], map(int, box))
                                    ),
                                    issue_id=event["issue_id"],
                                )
                            )
                boxes = [
                    (row["kind"], [int(row[key]) for key in ["x1", "y1", "x2", "y2"]])
                    for row in records
                ]
                writer.push(exact_blur(image, boxes), pts - meta["first_source_pts"])
                mask_writer.writerows(records)
                count += 1

        if replay_files is not None:
            for index, frame, _ in selected_frames(
                args.input, args.start_ns, args.end_ns
            ):
                emit([(index, frame.to_ndarray(format="bgr24"), frame.pts)], True)
            if pending is not None:
                raise ValueError("Replay mask refers to a frame outside the selection")
        elif len(ledger) == 1:
            index, frame, _ = next(
                selected_frames(args.input, args.start_ns, args.end_ns)
            )
            emit([(index, frame.to_ndarray(format="bgr24"), frame.pts)], True)
        else:
            ends = [item["frame_idx"] for item in plan if item["plate"]]
            buffer = []
            block = 1
            for index, frame, _ in selected_frames(
                args.input, args.start_ns, args.end_ns
            ):
                buffer.append((index, frame.to_ndarray(format="bgr24"), frame.pts))
                if index == ends[block]:
                    last = block == len(ends) - 1
                    emit(buffer, last)
                    buffer = buffer[-1:]
                    block += 1
        writer.close()
    if count != len(ledger):
        raise ValueError("Not all selected source frames were rendered")
    return video


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--models", type=Path, default=HERE / "models")
    parser.add_argument(
        "--start-ns",
        type=int,
        default=None,
        help="Inclusive time relative to source video PTS, in integer ns",
    )
    parser.add_argument(
        "--end-ns",
        type=int,
        default=None,
        help="Exclusive time relative to source video PTS, in integer ns",
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--encoder", choices=["software", "nvenc"], default="software")
    parser.add_argument(
        "--manual-json",
        type=Path,
        help="Source-bound masks with checked keyframe intervals",
    )
    parser.add_argument(
        "--replay-from",
        type=Path,
        help="Final mask bundle bound to the same source video and selected frame sequence",
    )
    args = parser.parse_args(argv)
    if args.replay_from and args.manual_json:
        parser.error("Replay already contains final masks; do not add manual masks")
    if args.output_dir.exists():
        parser.error(
            "Output directory must be new; existing data are never overwritten"
        )
    if not args.input.is_file():
        parser.error("Input video does not exist")
    source_hash = sha256(args.input)
    replay_files = None
    original_ledger = None
    if args.replay_from:
        saved, original_ledger, replay_files = source_bound_replay(
            args.replay_from, source_hash
        )
        start = saved.get("start_ns", saved.get("relative_start_ns", 0))
        end = saved.get("end_ns", saved.get("relative_end_ns"))
        if args.start_ns is not None and args.start_ns != int(start):
            parser.error("Replay selection differs from --start-ns")
        if args.end_ns is not None and (end is None or args.end_ns != int(end)):
            parser.error("Replay selection differs from --end-ns")
        args.start_ns = int(start)
        args.end_ns = int(end) if end is not None else None
    else:
        from download_models import check_models

        check_models(args.models)
    args.start_ns = args.start_ns if args.start_ns is not None else 0
    if args.start_ns < 0 or (args.end_ns is not None and args.end_ns <= args.start_ns):
        parser.error("Invalid half-open selection interval")
    cv2.setNumThreads(1)
    meta, ledger = frame_ledger(args.input, args.start_ns, args.end_ns)
    if original_ledger is not None:
        if len(ledger) != len(original_ledger) or any(
            int(a["source_pts"]) != int(b["source_pts"])
            or Fraction(a["source_time_base"]) != Fraction(b["source_time_base"])
            for a, b in zip(ledger, original_ledger)
        ):
            raise ValueError("Replay ledger differs from decoded source frames")
    manual = []
    if args.manual_json:
        payload = json.loads(args.manual_json.read_text())
        if payload["source_sha256"] != source_hash:
            raise ValueError("Manual masks belong to a different source video")
        manual = payload["masks"]
        validate_masks(
            manual,
            float(int(ledger[-1]["output_time_ns"]) / 1e9),
            meta["width"],
            meta["height"],
        )
    args.output_dir.mkdir(parents=True)
    write_csv(args.output_dir / "frame_timestamps.csv", ledger)
    plan, detections = (
        (None, None) if replay_files else baseline(args, ledger, args.output_dir)
    )
    video = render(
        args, meta, ledger, args.output_dir, plan, detections, manual, replay_files
    )
    proof = verify(video, meta, ledger)
    if sha256(args.input) != source_hash:
        raise ValueError("Source video changed during processing")
    import onnxruntime as ort

    environment = {
        name: importlib.metadata.version(name)
        for name in ["av", "numpy", "onnx", "opencv-python-headless"]
    }
    environment.update(
        onnxruntime=ort.__version__,
        available_execution_providers=ort.get_available_providers(),
    )
    if args.device == "cuda":
        import torch

        environment.update(torch=torch.__version__, cuda=torch.version.cuda)
    run = dict(
        meta,
        source_sha256=source_hash,
        start_ns=args.start_ns,
        end_ns=args.end_ns,
        device=args.device,
        encoder=args.encoder,
        mask_replay=bool(replay_files),
        manual_sha256=sha256(args.manual_json) if args.manual_json else None,
        parameters=json.loads((HERE / "parameters.json").read_text()),
        model_files=json.loads((HERE / "models.json").read_text()),
        code_sha256={path.name: sha256(path) for path in HERE.glob("*.py")},
        mask_files={"masks.csv.gz": sha256(args.output_dir / "masks.csv.gz")},
        frame_ledger_sha256=sha256(args.output_dir / "frame_timestamps.csv"),
        environment=environment,
        verification=proof,
        complete_human_review=False,
        release_approved=False,
    )
    (args.output_dir / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    print(
        json.dumps(
            dict(
                output=str(video),
                frames=proof["frames"],
                timestamp_verified=True,
                human_review_pending=True,
            )
        )
    )


if __name__ == "__main__":
    main()
