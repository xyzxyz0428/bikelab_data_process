"""FP32 YuNet CUDA inference with OpenCV-compatible preprocessing/decoding.

Reference algorithm: OpenCV FaceDetectorYN, modules/objdetect/src/face_detect.cpp
https://github.com/opencv/opencv/blob/4.x/modules/objdetect/src/face_detect.cpp
Only ONNX input/output shape annotations are made dynamic; weights are unchanged.
"""

from pathlib import Path

HERE = Path(__file__).resolve().parent
import torch
import onnxruntime as ort
import numpy as np
import cv2


def dynamic_model(model_dir):
    from dense_cpu import dynamic_model as verified_dynamic_model

    return verified_dynamic_model(model_dir)


class GpuDenseFace:
    def __init__(self, threshold=0.6, model_dir=None):
        assert torch.cuda.is_available()
        ort.preload_dlls(directory="")
        self.model_path = dynamic_model(model_dir or HERE / "models")
        self.sessions = {}
        self.threshold = threshold
        self.names = [
            f"{kind}_{stride}"
            for kind in ["cls", "obj", "bbox", "kps"]
            for stride in [8, 16, 32]
        ]

    def buffers(self, ph, pw):
        key = (ph, pw)
        if key in self.sessions:
            return self.sessions[key]
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3
        opts.add_free_dimension_override_by_name("height", ph)
        opts.add_free_dimension_override_by_name("width", pw)
        session = ort.InferenceSession(
            str(self.model_path),
            opts,
            providers=[
                (
                    "CUDAExecutionProvider",
                    {
                        "cudnn_conv_algo_search": "HEURISTIC",
                        "use_tf32": "0",
                        "enable_cuda_graph": "1",
                    },
                ),
                "CPUExecutionProvider",
            ],
        )
        assert (
            session.get_providers()[0] == "CUDAExecutionProvider"
        ), "Do not silently run a full CPU job"
        inp = torch.empty((1, 3, ph, pw), dtype=torch.float32, device="cuda")
        outputs = {}
        io = session.io_binding()
        io.bind_input(
            session.get_inputs()[0].name,
            "cuda",
            0,
            np.float32,
            tuple(inp.shape),
            inp.data_ptr(),
        )
        for name in self.names:
            kind, s = name.split("_")
            s = int(s)
            channels = {"cls": 1, "obj": 1, "bbox": 4, "kps": 10}[kind]
            shape = (1, ph // s * (pw // s), channels)
            out = torch.empty(shape, dtype=torch.float32, device="cuda")
            outputs[name] = out
            io.bind_output(name, "cuda", 0, np.float32, shape, out.data_ptr())
        self.sessions[key] = (session, io, inp, outputs)
        return self.sessions[key]

    def one_view(self, im):
        h, w = im.shape[:2]
        ph, pw = (h + 31) // 32 * 32, (w + 31) // 32 * 32
        z = cv2.copyMakeBorder(im, 0, ph - h, 0, pw - w, cv2.BORDER_CONSTANT, value=0)
        z = np.ascontiguousarray(z.transpose(2, 0, 1)[None], dtype=np.float32)
        session, io, inp, outputs = self.buffers(ph, pw)
        inp.copy_(torch.from_numpy(z))
        session.run_with_iobinding(io)
        io.synchronize_outputs()
        raw = {name: t.cpu().numpy() for name, t in outputs.items()}
        faces = []
        for stride in [8, 16, 32]:
            scores = np.sqrt(
                np.clip(raw[f"cls_{stride}"].reshape(-1), 0, 1)
                * np.clip(raw[f"obj_{stride}"].reshape(-1), 0, 1)
            )
            ids = np.flatnonzero(scores >= self.threshold)
            if not len(ids):
                continue
            b = raw[f"bbox_{stride}"].reshape(-1, 4)[ids]
            gx = (ids % (pw // stride)).astype(np.float32)
            gy = (ids // (pw // stride)).astype(np.float32)
            cx = (gx + b[:, 0]) * stride
            cy = (gy + b[:, 1]) * stride
            ww = np.exp(b[:, 2]) * stride
            hh = np.exp(b[:, 3]) * stride
            lm = raw[f"kps_{stride}"].reshape(-1, 5, 2)[ids].copy()
            lm[:, :, 0] = (lm[:, :, 0] + gx[:, None]) * stride
            lm[:, :, 1] = (lm[:, :, 1] + gy[:, None]) * stride
            for j, idx in enumerate(ids):
                faces.append(
                    dict(
                        box=[
                            float(cx[j] - ww[j] / 2),
                            float(cy[j] - hh[j] / 2),
                            float(ww[j]),
                            float(hh[j]),
                        ],
                        score=float(scores[idx]),
                        landmarks=lm[j],
                    )
                )
        if len(faces) > 1:
            keep = cv2.dnn.NMSBoxes(
                [[int(v) for v in f["box"]] for f in faces],
                [f["score"] for f in faces],
                self.threshold,
                0.3,
                top_k=5000,
            )
            faces = [faces[int(k)] for k in np.asarray(keep).reshape(-1)]
        return faces

    def detect(self, im):
        from detectors import nms

        h, w = im.shape[:2]
        result = []
        for view, x1, x2 in [
            ("full", 0, w),
            ("left_native_tile", 0, round(0.6 * w)),
            ("right_native_tile", round(0.4 * w), w),
        ]:
            crop = im[:, x1:x2]
            r = min(1.0, 1280 / max(crop.shape[:2]))
            z = (
                cv2.resize(crop, (round(crop.shape[1] * r), round(crop.shape[0] * r)))
                if r != 1
                else crop
            )
            for f in self.one_view(z):
                a, b, c, d = f["box"]
                box = np.array([a, b, a + c, b + d]) / r + [x1, 0, x1, 0]
                box[[0, 2]] = np.clip(box[[0, 2]], 0, w)
                box[[1, 3]] = np.clip(box[[1, 3]], 0, h)
                if box[2] <= box[0] or box[3] <= box[1]:
                    continue
                result.append(
                    dict(
                        kind="face",
                        detector="yunet_dense_native_tiles_gpu",
                        view=view,
                        score=f["score"],
                        box=box.tolist(),
                        landmarks=(f["landmarks"] / r + [x1, 0]).tolist(),
                    )
                )
        return nms(result, 0.35)
