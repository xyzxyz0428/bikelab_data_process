# Third-party sources and licenses

BikeLab code in this folder uses the [Apache License 2.0](LICENSE).
Copyright 2026 BikeLab contributors. Third-party components retain their licenses.
Model weights are downloaded separately and identified in [models.json](models.json).

| Component | Use | License and reference |
|---|---|---|
| [YuNet / OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | Face model, 2023mar | MIT. Copyright Shiqi Yu. [License](licenses/YuNet-MIT.txt). Wu, Peng and Yu (2023), [DOI](https://doi.org/10.1007/s11633-023-1423-y). |
| [Open Image Models](https://github.com/ankandrew/open-image-models) | YOLOv9-t plate models and preprocessing reference | Repository code uses MIT. Copyright ankandrew. [License](licenses/Open-Image-Models-MIT.txt). YOLOv9 reference: Wang, Yeh and Liao (2025), ECCV 2024, [DOI](https://doi.org/10.1007/978-3-031-72751-1_1). |
| [NanoDet / OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_nanodet) | Person and vehicle helper model; `nanodet_opencv.py` | Apache 2.0. Helper author: Sri Siddarth Chakaravarthy, OpenCV GSoC 2022. The helper is copied unchanged. [NanoDet project](https://github.com/RangiLyu/nanodet). |
| [OpenCV](https://github.com/opencv/opencv) | Image operations, optical flow and YuNet decoding reference | Apache 2.0. [Bradski (2000)](https://github.com/opencv/opencv/wiki/CiteOpenCV). CPU and CUDA wrappers follow [FaceDetectorYN decoding](https://github.com/opencv/opencv/blob/4.x/modules/objdetect/src/face_detect.cpp). |
| [EgoBlur](https://github.com/facebookresearch/EgoBlur) | Attribution for additional masks in final dataset annotations | Apache 2.0. Raina et al. (2023), [arXiv](https://arxiv.org/abs/2308.13093). No EgoBlur code or weights are bundled. |

`nanodet_opencv.py` SHA256:
`5ba84922eaefdc48d0066cffdfb721d0d434c5f3b92213563161e00da26cea1b`.

## Dependencies

Dependencies are installed from the requirement files.

| Dependency | License source |
|---|---|
| NumPy | [BSD 3-Clause](https://github.com/numpy/numpy/blob/main/LICENSE.txt) |
| OpenCV Python | [Distribution licenses](https://github.com/opencv/opencv-python/blob/4.x/LICENSE.txt) |
| ONNX | [Apache 2.0](https://github.com/onnx/onnx/blob/main/LICENSE) |
| ONNX Runtime | [MIT](https://github.com/microsoft/onnxruntime/blob/main/LICENSE) |
| PyTorch | [BSD-style license and bundled notices](https://github.com/pytorch/pytorch/blob/main/LICENSE) |
| PyAV | [BSD 3-Clause](https://github.com/PyAV-Org/PyAV/blob/master/LICENSE.txt) |
| FFmpeg | [LGPL or GPL, depending on build options](https://ffmpeg.org/legal.html) |

The source-code license does not replace the terms for model weights or bundled
binaries. The Open Image Models license above identifies its repository code.
Weight redistribution follows the terms of the upstream model release.
Research and software references are provided in [references.bib](references.bib).
Optical flow is cited to Lucas and Kanade (1981). Model architecture, software
and weight sources have separate entries in that file.
