# Video blurring method

All available Tobii scene-video segments within the publication-selected
recordings were processed for face and license plate blurring.

Pretrained YuNet ([Wu et al., 2023](https://doi.org/10.1007/s11633-023-1423-y))
detects faces in every frame using the full image and two overlapping side views.
YOLOv9-t ([Wang et al., 2025](https://doi.org/10.1007/978-3-031-72751-1_1))
detects license plates using weights from
[Open Image Models](https://github.com/ankandrew/open-image-models).
[NanoDet](https://github.com/RangiLyu/nanodet) person and vehicle detections
guide additional region checks. Person geometry also
provides approximate head masks, recorded separately from face detections.
Baseline masks are propagated forward and backward within short temporal
blocks using pyramidal Lucas-Kanade optical flow
([Lucas and Kanade, 1981](https://ijcai.org/proceedings/1981/0127.pdf);
[OpenCV implementation](https://docs.opencv.org/4.10.0/dc/d6b/group__video__track.html)).
These masks are combined with direct per-frame face detections and any manual
masks. Expanded target regions are pixelated and Gaussian-blurred using
[OpenCV](https://github.com/opencv/opencv/wiki/CiteOpenCV).
No models are trained or fine-tuned.

| Step | Fixed setting |
|---|---|
| Face model | YuNet 2023mar, FP32, confidence threshold 0.6 |
| Face views | Full image; left 60% and right 60% of image width; longest edge at most 1280 pixels per view |
| Baseline intervals | Faces 0.2 s; plates 0.4 s; helpers 0.8 s; lower plate tiles 1.6 s |
| Plate models | YOLOv9-t 640 and 384-pixel region model, confidence threshold 0.2 |
| Guided regions | Person-region face threshold 0.55; person head-mask threshold 0.5; at most four vehicle regions per helper frame |
| Tracking | Bidirectional pyramidal Lucas–Kanade flow; nominal 0.4 s blocks; 640×360 flow images; forward/backward error below 1.8 pixels |
| Track bounds | At most two failed-frame holds; width and height limited to 0.75–1.25 times the detection box |
| Automatic mask padding | Face dimensions multiplied by 1.18, then 3 pixels added on each side; plates multiplied by 1.12, then 2 pixels added on each side |
| Pixelation | Face grid 6×6; plate grid 3×2; resized back to the mask dimensions |
| Gaussian blur | 15×15 kernel, sigma 4 |
| Encoding | Software H.264, CRF 23, preset `fast`; or H.264 NVENC, CQ 23, preset `p4`; no B frames |

Source dimensions and frame-to-frame presentation times are preserved.
The first retained frame defines output time zero. Audio is omitted.
Complete output decoding checks frame count, dimensions and exact rational PTS.
Input, model, code and output SHA256 values are recorded in `run.json`.
Final masks are saved for replay, including any manual corrections.

Dataset video availability is recorded in the index sheet `Tobii_video_status`.
Complete human review is pending. Privacy recall has not been measured.

The code is available in
[tobii_video_blur](https://github.com/xyzxyz0428/bikelab_data_process/tree/main/tobii_video_blur).
Model files and checksums are listed in [models.json](models.json).
BibTeX entries are in [references.bib](references.bib).
References and licenses are listed in [THIRD_PARTY.md](THIRD_PARTY.md).
