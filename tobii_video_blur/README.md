# Tobii scene-video blurring

**All available Tobii scene-video segments within the publication-selected
recordings were processed for face and license-plate blurring.**

This folder contains the final SOP code, fixed parameters and model checksums.
Source-video availability is recorded in
the dataset index, sheet `Tobii_video_status`. Automatic processing is complete;
complete human review remains pending. Processing every available frame does
not establish that every identifying object was detected.

## Run

Python 3.10 on Ubuntu 22.04 is the reference environment. After downloading
the models, inference and video processing run locally.

```bash
cd tobii_video_blur
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python download_models.py
python run.py --input /path/to/scenevideo.mp4 --output-dir runs/example
```

The default processes all available source frames. To select a half-open
interval, supply integer nanoseconds relative to the source video's PTS:

```bash
python run.py --input /path/to/scenevideo.mp4 --output-dir runs/selected \
  --start-ns 60000000000 --end-ns 180000000000
```

For BikeLab publication bounds, calculate these offsets by subtracting the
`recording.g3.created` epoch from the selected start/end Unix nanoseconds.
Keep nanoseconds as integers; do not convert the absolute epoch through a
floating-point timestamp. The output starts at the first retained frame and
keeps every subsequent source-frame time difference. Other modalities are
not shifted or rewritten.

For CUDA/NVENC execution, use a separate environment with
`requirements-gpu.txt`, a working CUDA 12.8-compatible NVIDIA driver and
system FFmpeg with `h264_nvenc`, then add `--device cuda --encoder nvenc`.
Install either the CPU or GPU requirements in an environment, not both.

## Outputs and reproduction

Each new output directory contains `scenevideo_blurred.mp4`,
`frame_timestamps.csv`, `masks.csv.gz`, detection logs and `run.json`.
The run record contains source/model/code hashes, settings, versions and
complete frame/PTS verification. Existing output directories are refused;
interrupted runs use a new directory.

To reproduce the masking decisions exactly, use a saved, source-bound mask
log rather than rerunning detection:

```bash
python run.py --input /path/to/the_same_source.mp4 \
  --replay-from runs/selected --output-dir runs/replayed
```

The input SHA256, selected frame sequence and mask PTS must match. Outputs
with manual corrections require the corresponding final mask files as well
as the source video. Dataset files are supplied separately from this code.
CPU/GPU numerical differences and software/NVENC encoding can change pixels
or threshold-borderline detections; byte-identical MP4 reproduction is not
claimed.

Optional manual repairs use `--manual-json repairs.json` with this structure:

```json
{"source_sha256":"SHA256_OF_THE_INPUT_VIDEO","masks":[
  {"issue_id":"M1","kind":"face","start_s":1.0,"end_s":1.4,
   "keyframes":[{"time_s":1.0,"box":[100,100,150,160]},
                {"time_s":1.4,"box":[110,100,160,160]}]}
]}
```

Times are relative to the first retained frame; boxes are native-pixel
`[x1,y1,x2,y2]` coordinates. Use checked short intervals for the same object.
Review repaired intervals and boundaries at native resolution.

## Method and references

- [METHODS.md](METHODS.md): manuscript wording and processing details.
- [parameters.json](parameters.json): fixed settings documented by this code
  version, not an editable runtime configuration.
- [models.json](models.json): original weight URLs, sizes and SHA256.
- [THIRD_PARTY.md](THIRD_PARTY.md) and [references.bib](references.bib):
  component attribution, licence scope and citations.

After installing dependencies, run `python smoke_test.py`. It generates a
synthetic variable-frame-rate video, runs real model inference, replays saved
masks and checks frame/PTS preservation and input integrity. It uses no
identifiable dataset images. This is a reproducibility check, not a privacy
recall evaluation.
