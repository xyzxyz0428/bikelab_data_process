# Third-party components and citations

Original and adapted BikeLab code in this folder is provided under the
[Apache License 2.0](LICENSE), copyright 2026 BikeLab contributors.
Third-party components retain their own licences. No pretrained weights,
raw recordings or dataset-specific manual annotations are bundled here.

| Component | Contribution | Upstream licence and attribution |
|---|---|---|
| [YuNet / OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | Pretrained `2023mar` face model | MIT for that model directory; copyright Shiqi Yu; [notice](licenses/YuNet-MIT.txt). Cite Wu, Peng and Yu (2023), DOI [10.1007/s11633-023-1423-y](https://doi.org/10.1007/s11633-023-1423-y). |
| [Open Image Models](https://github.com/ankandrew/open-image-models) | YOLOv9-t 640/384 plate-model exports and preprocessing/postprocessing reference | Repository code: MIT, copyright ankandrew; [notice](licenses/Open-Image-Models-MIT.txt). Exact downloaded model files are identified in `models.json`; obtain them from the original release and consult the upstream terms before redistributing weights. Cite the model repository as well as Wang, Yeh and Liao (2024), [arXiv:2402.13616](https://arxiv.org/abs/2402.13616). |
| [NanoDet / OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_nanodet) | Person/vehicle helper model and `nanodet_opencv.py` | Apache 2.0 for that directory; `nanodet_opencv.py` is an unmodified copy of the upstream helper, SHA256 `5ba84922eaefdc48d0066cffdfb721d0d434c5f3b92213563161e00da26cea1b`. Contributor: Sri Siddarth Chakaravarthy, OpenCV GSoC 2022. [Original project](https://github.com/RangiLyu/nanodet). |
| [OpenCV](https://github.com/opencv/opencv) | Image operations, optical flow and FaceDetectorYN decoding reference | Apache 2.0 for the relevant OpenCV 4.x code. Our CUDA/CPU YuNet wrappers implement the [FaceDetectorYN decoding procedure](https://github.com/opencv/opencv/blob/4.x/modules/objdetect/src/face_detect.cpp). They are adapted wrappers, not unmodified upstream files. |
| [EgoBlur](https://github.com/facebookresearch/EgoBlur) | Additional mask annotations present in final mask files | Apache 2.0. Cite Raina et al. (2023), [arXiv:2308.13093](https://arxiv.org/abs/2308.13093), for those annotations. Mask replay needs no EgoBlur installation. No EgoBlur code or weights are bundled. |

## Runtime dependencies

These are installed separately; their code and binaries are not vendored:

| Dependency | Upstream licence information |
|---|---|
| NumPy | [BSD 3-Clause](https://github.com/numpy/numpy/blob/main/LICENSE.txt) |
| OpenCV Python | [OpenCV Python distribution licences](https://github.com/opencv/opencv-python/blob/4.x/LICENSE.txt); wheels may bundle additional components |
| ONNX | [Apache 2.0](https://github.com/onnx/onnx/blob/main/LICENSE) |
| ONNX Runtime | [MIT](https://github.com/microsoft/onnxruntime/blob/main/LICENSE) |
| PyTorch, optional CUDA path | [BSD-style licence and bundled notices](https://github.com/pytorch/pytorch/blob/main/LICENSE) |
| PyAV | [BSD 3-Clause](https://github.com/PyAV-Org/PyAV/blob/master/LICENSE.txt); linked FFmpeg libraries have separate terms |
| FFmpeg, optional NVENC path | [LGPL/GPL depending on build configuration](https://ffmpeg.org/legal.html); inspect the installed build before redistributing binaries |

Model architecture, training code, exported weights and runtime libraries
are separate artefacts. This folder does not relicense upstream weights or
the YOLOv9 training repository. Preserve MIT notices and the Apache licence
when redistributing the corresponding code, and identify any changes.

`references.bib` contains the research citations and software-source entries.
Pin the BikeLab commit in a manuscript rather than citing a moving branch
as the only record of the implementation.
