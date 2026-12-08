"""FP32 YuNet face detection on CPU."""

from pathlib import Path
import cv2
import numpy as np
import onnx
import onnxruntime as ort
from detectors import nms


def dynamic_model(model_dir):
    source = Path(model_dir) / "face_detection_yunet_2023mar.onnx"
    dest = Path(model_dir) / "face_detection_yunet_2023mar_dynamic.onnx"
    model = onnx.load(str(source))
    shape = model.graph.input[0].type.tensor_type.shape
    for i, name in [(2, "height"), (3, "width")]:
        shape.dim[i].ClearField("dim_value")
        shape.dim[i].dim_param = name
    for output in model.graph.output:
        if len(output.type.tensor_type.shape.dim) > 1:
            output.type.tensor_type.shape.dim[1].ClearField("dim_value")
            output.type.tensor_type.shape.dim[1].dim_param = "anchors_" + output.name
    del model.graph.value_info[:]
    data = model.SerializeToString()
    if dest.exists() and dest.read_bytes() != data:
        raise ValueError(
            "Derived YuNet file differs from the verified source; use a clean model directory"
        )
    if not dest.exists():
        dest.write_bytes(data)
    return dest


class CpuDenseFace:
    def __init__(self, threshold=0.6, model_dir=None):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(dynamic_model(model_dir)), opts, providers=["CPUExecutionProvider"]
        )
        self.threshold = threshold

    def one_view(self, im):
        h, w = im.shape[:2]
        ph, pw = (h + 31) // 32 * 32, (w + 31) // 32 * 32
        padded = cv2.copyMakeBorder(
            im, 0, ph - h, 0, pw - w, cv2.BORDER_CONSTANT, value=0
        )
        tensor = np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32)
        names = [o.name for o in self.session.get_outputs()]
        raw = dict(
            zip(
                names,
                self.session.run(None, {self.session.get_inputs()[0].name: tensor}),
            )
        )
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
        h, w = im.shape[:2]
        result = []
        for view, x1, x2 in [
            ("full", 0, w),
            ("left_native_tile", 0, round(0.6 * w)),
            ("right_native_tile", round(0.4 * w), w),
        ]:
            crop = im[:, x1:x2]
            ratio = min(1.0, 1280 / max(crop.shape[:2]))
            image = (
                cv2.resize(
                    crop, (round(crop.shape[1] * ratio), round(crop.shape[0] * ratio))
                )
                if ratio != 1
                else crop
            )
            for face in self.one_view(image):
                a, b, c, d = face["box"]
                box = np.array([a, b, a + c, b + d]) / ratio + [x1, 0, x1, 0]
                box[[0, 2]] = np.clip(box[[0, 2]], 0, w)
                box[[1, 3]] = np.clip(box[[1, 3]], 0, h)
                if box[2] > box[0] and box[3] > box[1]:
                    result.append(
                        dict(
                            kind="face",
                            detector="yunet_dense_native_tiles_cpu",
                            view=view,
                            score=face["score"],
                            box=box.tolist(),
                        )
                    )
        return nms(result, 0.35)
