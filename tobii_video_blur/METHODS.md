# Video de-identification

## Suggested manuscript wording

All available Tobii scene-video segments within the publication-selected
recordings were processed for face and licence-plate blurring. We used
pretrained YuNet (2023mar) for face detection and YOLOv9-t licence-plate
models from Open Image Models. YuNet was evaluated on every retained frame
using a full-frame view and two overlapping lateral views. Periodic NanoDet
person/vehicle detections guided additional region checks; approximate
head-region masks were recorded separately from face detections. Baseline
masks were propagated within bounded temporal blocks and retained together
with the direct per-frame face detections. Expanded face and plate regions
were pixelated and Gaussian-blurred at native video resolution. Original
inter-frame presentation times were retained, with the first retained frame
as the output time origin. Outputs were fully decoded to verify frame count,
dimensions and frame-by-frame timing, and source/output checksums were
recorded. The processing code, parameters and model checksums are provided
in the `tobii_video_blur` folder of this repository.

**Current review status:** complete human review is pending. Do not describe
the outputs as fully reviewed or claim a measured privacy recall until that
work has been completed.

## Fixed processing details

| Step | Setting |
|---|---|
| Dense face detection | FP32 YuNet, confidence 0.6, each source frame; whole image and left/right views spanning 60% of the width with 20% full-width overlap; each view capped at 1280 px on its longest edge |
| Baseline detection | Face anchors every 0.2 s, plates every 0.4 s, NanoDet helpers every 0.8 s, lower plate tiles every 1.6 s |
| Guided detections | YuNet person-region recheck at 0.55; geometric head fallback at person confidence 0.5; up to four vehicle plate ROIs |
| Bounded mask propagation | Bidirectional pyramidal Lucas–Kanade flow inside 0.4 s blocks; forward/backward error below 1.8 px on the 640×360 flow image; at most two failed-frame holds; size limited to 0.75–1.25× the anchor |
| Region padding | Face: 1.18× dimensions plus 3 px each side; plate: 1.12× plus 2 px each side |
| Masking | Face pixelation grid 6×6; plate grid 3×2; resize back, then Gaussian kernel 15×15, sigma 4 |
| Video | Native dimensions, no audio, source-frame PTS differences preserved |
| Encoding | FFmpeg H.264 NVENC, preset p4, CQ 23, no B frames; the portable CPU command uses H.264 software encoding |
| Validation | Complete output decode and exact rational frame-PTS comparison; source, model and output SHA256 checks |

Final mask files include any additional masks and manual annotations used
for the delivered video. Replaying these source-bound masks reproduces the
masking decisions. No model was trained or fine-tuned for this processing.

## 中文方法简述

对所选发布范围内全部现有 Tobii 场景视频进行了人脸和车牌模糊处理。
流程采用预训练 YuNet 人脸模型、YOLOv9-t 车牌模型和 NanoDet 辅助候选区域检测，
结合逐帧多视图检测、有界跨帧遮挡框传播及必要的人工修正。对扩展后的目标区域
进行像素化和高斯模糊，保留视频原生分辨率与帧间时间关系。完整解码输出视频，
逐帧核对帧数和时间戳，并记录源文件、模型及输出文件校验值。完整人工复核尚待完成。

## Code availability

The custom video-processing code and fixed parameters are available at
https://github.com/xyzxyz0428/bikelab_data_process/tree/main/tobii_video_blur.
For a submitted manuscript, cite the immutable release commit.
