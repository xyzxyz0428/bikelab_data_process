"""Integer-PTS selection and complete decode verification, with no audio output."""

import csv
import hashlib
from fractions import Fraction
from pathlib import Path
import av


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def selected_frames(path, start_ns=0, end_ns=None):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        stream.codec_context.thread_count = 2
        container.seek(max(0, (start_ns // 1000) - 2_000_000), backward=True)
        index = 0
        for frame in container.decode(stream):
            if frame.pts is None:
                raise ValueError("Source frame has no PTS")
            ns = round(Fraction(frame.pts) * stream.time_base * 10**9)
            if ns < start_ns:
                continue
            if end_ns is not None and ns >= end_ns:
                break
            yield index, frame, ns
            index += 1


def frame_ledger(path, start_ns, end_ns):
    rows = []
    first = None
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        meta = dict(
            width=stream.width,
            height=stream.height,
            source_time_base=str(stream.time_base),
            source_average_rate=str(stream.average_rate or Fraction(25)),
        )
    for index, frame, ns in selected_frames(path, start_ns, end_ns):
        first = frame.pts if first is None else first
        if rows and frame.pts <= rows[-1]["source_pts"]:
            raise ValueError("Source PTS must increase strictly")
        if Fraction(frame.time_base) != Fraction(meta["source_time_base"]):
            raise ValueError("Source time base changed")
        rows.append(
            dict(
                output_frame_idx=index,
                source_pts=frame.pts,
                source_time_base=str(frame.time_base),
                source_recording_relative_ns=str(ns),
                output_pts=frame.pts - first,
                output_time_ns=str(
                    round((frame.pts - first) * frame.time_base * 10**9)
                ),
            )
        )
    if not rows:
        raise ValueError("No source video frames in the selected interval")
    meta.update(frames=len(rows), first_source_pts=first)
    return meta, rows


class SoftwareWriter:
    def __init__(self, path, width, height, tb, rate, cq=23):
        self.tb = Fraction(tb)
        self.container = av.open(
            str(path),
            "w",
            format="mp4",
            options={
                "movflags": "+faststart",
                "video_track_timescale": str(self.tb.denominator),
            },
        )
        self.stream = self.container.add_stream("libx264", rate=Fraction(rate))
        self.stream.width = width
        self.stream.height = height
        self.stream.pix_fmt = "yuv420p"
        self.stream.time_base = self.tb
        self.stream.codec_context.time_base = self.tb
        self.stream.options = {
            "crf": str(cq),
            "preset": "fast",
            "bf": "0",
            "threads": "2",
        }

    def push(self, image, pts):
        frame = av.VideoFrame.from_ndarray(image, format="bgr24")
        frame.pts = int(pts)
        frame.time_base = self.tb
        for packet in self.stream.encode(frame):
            self.container.mux(packet)

    def close(self):
        for packet in self.stream.encode():
            self.container.mux(packet)
        self.container.close()


def verify(path, meta, ledger):
    tb = Fraction(meta["source_time_base"])
    count = 0
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        if container.streams.audio:
            raise ValueError("Unexpected output audio")
        if (stream.width, stream.height) != (meta["width"], meta["height"]):
            raise ValueError("Output dimensions changed")
        for frame in container.decode(stream):
            if count >= len(ledger):
                raise ValueError("Unexpected extra output frame")
            if frame.pts * stream.time_base != int(ledger[count]["output_pts"]) * tb:
                raise ValueError(f"Output PTS mismatch at frame {count}")
            count += 1
    if count != len(ledger):
        raise ValueError("Output frame count mismatch")
    return dict(
        frames=count,
        width=meta["width"],
        height=meta["height"],
        audio=False,
        max_timestamp_error_us=0,
        sha256=sha256(path),
    )


def write_csv(path, rows):
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
