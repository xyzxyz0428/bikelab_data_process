# Tobii video blurring

This module detects and blurs faces and license plates in Tobii scene videos.
Processing runs locally. The source video is read without modification.

## Install and test

Tested with Python 3.10 on Ubuntu 22.04. Run these commands from the repository root:

```bash
cd tobii_video_blur
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python download_models.py
python smoke_test.py
```

The test creates a short synthetic video with variable frame intervals.
It checks model inference, masking, replay, interval selection and source integrity.
Model files are downloaded from the URLs in [models.json](models.json).
Each file is checked by size and SHA256. Model download requires network access.

## Process a video

```bash
python run.py --input /path/to/scenevideo.mp4 --output-dir runs/example
```

The output directory must be new. The default processes every source frame.
To process 60–180 seconds, use an inclusive start and an exclusive end:

```bash
python run.py --input /path/to/scenevideo.mp4 --output-dir runs/selected \
  --start-ns 60000000000 --end-ns 180000000000
```

Bounds are integer nanoseconds on the source video's presentation timestamp
(PTS) timeline. For BikeLab recordings, subtract `recording.g3.created` from
the selected UTC bounds using integer nanoseconds. Output time zero is the
first retained frame. All source-frame time differences are preserved.
Output dimensions match the source. Audio is omitted.

| Output | Content |
|---|---|
| `scenevideo_blurred.mp4` | Processed video |
| `frame_timestamps.csv` | Source and output frame timestamps |
| `masks.csv.gz` | Final mask coordinates for each frame |
| `detections.jsonl` | Baseline detections |
| `dense_detections.jsonl.gz` | Per-frame face detections |
| `run.json` | Input, model, code, mask and timestamp-file hashes, settings, versions and verification results |

Every output video is fully decoded to check frame count, dimensions and PTS.
An interrupted run requires a new output directory.

## Replay final masks

```bash
python run.py --input /path/to/scenevideo.mp4 \
  --replay-from runs/selected --output-dir runs/replayed
```

Replay uses saved masks without model inference. File checksums, the frame
sequence and mask timestamps must match. Runs with manual corrections require
their final mask files. Videos and dataset annotations are not included here.
Encoded pixels and file hashes can differ between encoders and CPU/GPU providers.

## Add manual masks

Pass `--manual-json repairs.json` during processing. The JSON file contains:

```json
{"source_sha256":"SHA256_OF_THE_INPUT_VIDEO","masks":[
  {"issue_id":"M1","kind":"face","start_s":1.0,"end_s":1.4,
   "keyframes":[{"time_s":1.0,"box":[100,100,150,160]},
                {"time_s":1.4,"box":[110,100,160,160]}]}
]}
```

Times are seconds from the first retained frame. Boxes use source-image pixels
in `[x1,y1,x2,y2]` order. Valid kinds are `face` and `plate`. Coordinates are
linearly interpolated within each interval. Manual boxes are applied as supplied,
without automatic padding. Each interval refers to one object.

## GPU execution

Use a separate environment with `requirements-gpu.txt`, a CUDA 12.8-compatible
NVIDIA driver and system FFmpeg with `h264_nvenc`. Add `--device cuda --encoder nvenc`
to the processing command. CPU and GPU requirement files are alternatives.

## Method and sources

- [METHODS.md](METHODS.md): detection, tracking and masking method.
- [parameters.json](parameters.json): fixed settings used by the code.
- [THIRD_PARTY.md](THIRD_PARTY.md): component licenses and sources.
- [references.bib](references.bib): research and software references.

`parameters.json` records the fixed settings; it is not a runtime configuration file.
