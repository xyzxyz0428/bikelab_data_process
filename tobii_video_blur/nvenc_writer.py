"""Timestamped raw NUT pipe to the system FFmpeg NVENC encoder."""

import subprocess
from pathlib import Path
from fractions import Fraction
import av


class NvencWriter:
    def __init__(self, path, width, height, tb, rate, cq=23):
        self.path = Path(path)
        assert not self.path.exists()
        self.tb = Fraction(tb)
        log = self.path.with_suffix(".ffmpeg.log")
        self.log = log.open("wb")
        args = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "nut",
            "-i",
            "pipe:0",
            "-map",
            "0:v:0",
            "-c:v",
            "h264_nvenc",
            "-preset",
            "p4",
            "-rc",
            "vbr",
            "-cq",
            str(cq),
            "-b:v",
            "0",
            "-bf",
            "0",
            "-pix_fmt",
            "yuv420p",
            "-vsync",
            "0",
            "-enc_time_base",
            f"{self.tb.numerator}:{self.tb.denominator}",
            "-video_track_timescale",
            str(self.tb.denominator),
            "-an",
            "-movflags",
            "+faststart",
            str(path),
        ]
        self.proc = subprocess.Popen(
            args, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self.log
        )
        self.container = av.open(self.proc.stdin, mode="w", format="nut")
        self.stream = self.container.add_stream("rawvideo", rate=Fraction(rate))
        self.stream.width = width
        self.stream.height = height
        self.stream.pix_fmt = "bgr24"
        self.stream.time_base = self.tb
        self.stream.codec_context.time_base = self.tb

    def push(self, im, pts):
        f = av.VideoFrame.from_ndarray(im, format="bgr24")
        f.pts = int(pts)
        f.time_base = self.tb
        for packet in self.stream.encode(f):
            self.container.mux(packet)

    def close(self):
        for packet in self.stream.encode():
            self.container.mux(packet)
        self.container.close()
        self.proc.stdin.close()
        code = self.proc.wait()
        self.log.close()
        if code:
            raise RuntimeError(f'NVENC failed: {self.path.with_suffix(".ffmpeg.log")}')
