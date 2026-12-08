"""Local YuNet face and YOLOv9 plate detectors; no recognition or uploads.

Plate preprocessing/postprocessing follows the model author's implementation:
https://github.com/ankandrew/open-image-models/tree/main/open_image_models/detection/core/yolo_v9
YuNet source: https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet
"""

from pathlib import Path

HERE = Path(__file__).resolve().parent
import cv2, numpy as np, onnxruntime as ort
from nanodet_opencv import NanoDet


def iou(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    lo = np.maximum(a[:2], b[:2])
    hi = np.minimum(a[2:], b[2:])
    x = np.maximum(0, hi - lo).prod()
    return x / max(1, (a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod() - x)


def nms(items, threshold=0.4):
    result = []
    for d in sorted(items, key=lambda r: r["score"], reverse=True):
        if not any(
            d["kind"] == a["kind"] and iou(d["box"], a["box"]) > threshold
            for a in result
        ):
            result.append(d)
    return result


class Detectors:
    def __init__(
        self, face_threshold=0.6, plate_threshold=0.25, face_edge=1280, model_dir=None
    ):
        model_dir = Path(model_dir) if model_dir else HERE / "models"
        cv2.setNumThreads(1)
        self.face_threshold = face_threshold
        self.plate_threshold = plate_threshold
        self.face_edge = face_edge
        self.face = cv2.FaceDetectorYN.create(
            str(model_dir / "face_detection_yunet_2023mar.onnx"),
            "",
            (320, 320),
            face_threshold,
            0.3,
            5000,
        )
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 3
        opts.inter_op_num_threads = 1
        self.plate = ort.InferenceSession(
            str(model_dir / "yolo-v9-t-640-license-plates-end2end.onnx"),
            opts,
            providers=["CPUExecutionProvider"],
        )
        self.input = self.plate.get_inputs()[0].name
        self.roi_plate = ort.InferenceSession(
            str(model_dir / "yolo-v9-t-384-license-plates-end2end.onnx"),
            opts,
            providers=["CPUExecutionProvider"],
        )
        self.guide = NanoDet(
            str(model_dir / "object_detection_nanodet_2022nov.onnx"),
            0.35,
            0.5,
            cv2.dnn.DNN_BACKEND_OPENCV,
            cv2.dnn.DNN_TARGET_CPU,
        )

    def faces(self, im):
        h, w = im.shape[:2]
        scale = min(1, self.face_edge / max(w, h))
        new = (round(w * scale), round(h * scale))
        x = cv2.resize(im, new) if scale != 1 else im
        self.face.setInputSize(new)
        _, rows = self.face.detect(x)
        out = []
        for r in rows if rows is not None else []:
            b = np.array([r[0], r[1], r[0] + r[2], r[1] + r[3]]) / scale
            b[[0, 2]] = np.clip(b[[0, 2]], 0, w)
            b[[1, 3]] = np.clip(b[[1, 3]], 0, h)
            if b[2] > b[0] and b[3] > b[1]:
                out.append(
                    dict(
                        kind="face",
                        score=float(r[-1]),
                        box=b.tolist(),
                        detector="yunet",
                        view="full",
                    )
                )
        return out

    def _plates(self, im, offset=(0, 0), view="full", roi=False):
        model = self.roi_plate if roi else self.plate
        edge = 384 if roi else 640
        h, w = im.shape[:2]
        r = min(edge / h, edge / w)
        nw, nh = round(w * r), round(h * r)
        dx, dy = (edge - nw) / 2, (edge - nh) / 2
        x = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
        x = cv2.copyMakeBorder(
            x,
            round(dy - 0.1),
            round(dy + 0.1),
            round(dx - 0.1),
            round(dx + 0.1),
            cv2.BORDER_CONSTANT,
            value=(114, 114, 114),
        )
        x = (
            np.ascontiguousarray(x.transpose(2, 0, 1)[::-1][None], dtype=np.float32)
            / 255
        )
        rows = model.run(None, {model.get_inputs()[0].name: x})[0]
        out = []
        for row in rows:
            score = float(row[6])
            if score < self.plate_threshold:
                continue
            b = (np.array(row[1:5], float) - [dx, dy, dx, dy]) / r
            b[[0, 2]] = np.clip(b[[0, 2]], 0, w)
            b[[1, 3]] = np.clip(b[[1, 3]], 0, h)
            if b[2] <= b[0] or b[3] <= b[1]:
                continue
            b += [offset[0], offset[1], offset[0], offset[1]]
            out.append(
                dict(
                    kind="plate",
                    score=score,
                    box=b.tolist(),
                    detector="yolov9_t384" if roi else "yolov9_t640",
                    view=view,
                )
            )
        return out

    def plates(self, im, tiles=True):
        h, w = im.shape[:2]
        out = self._plates(im)
        if tiles:
            y = round(h * 0.22)
            a = round(w * 0.59)
            b = round(w * 0.41)
            out += self._plates(im[y:, :a], (0, y), "left_lower_tile")
            out += self._plates(im[y:, b:], (b, y), "right_lower_tile")
        return nms(out)

    def helpers(self, im, faces, plates, vehicle_rois=True):
        """Recheck guided ROIs; head masks are explicitly not face detections."""
        h, w = im.shape[:2]
        r = min(416 / h, 416 / w)
        nw, nh = round(w * r), round(h * r)
        dx = (416 - nw) // 2
        dy = (416 - nh) // 2
        x = cv2.copyMakeBorder(
            cv2.resize(im, (nw, nh)),
            dy,
            416 - nh - dy,
            dx,
            416 - nw - dx,
            cv2.BORDER_CONSTANT,
            value=(114, 114, 114),
        )
        rows = self.guide.infer(x)
        guides = []
        extra = []
        for row in rows:
            cl = int(row[5])
            score = float(row[4])
            if cl not in [0, 2, 5, 7]:
                continue
            b = (row[:4] - [dx, dy, dx, dy]) / r
            b[[0, 2]] = np.clip(b[[0, 2]], 0, w)
            b[[1, 3]] = np.clip(b[[1, 3]], 0, h)
            if b[2] <= b[0] or b[3] <= b[1]:
                continue
            guides.append(dict(class_id=cl, score=score, box=b.tolist()))
        for g in guides:
            if g["class_id"] != 0 or g["score"] < 0.5:
                continue
            a, b, c, d = g["box"]
            bw, bh = c - a, d - b
            if bh < 20:
                continue
            # Skip head fallback when an actual face is already found here.
            upper = [a, b, c, b + 0.38 * bh]
            if any(
                iou(f["box"], upper) > 0.05
                or (
                    a < sum(f["box"][::2]) / 2 < c
                    and b < sum(f["box"][1::2]) / 2 < b + 0.38 * bh
                )
                for f in faces
            ):
                continue
            x1, y1, x2, y2 = map(
                int,
                [
                    max(0, a - 0.1 * bw),
                    max(0, b - 0.05 * bh),
                    min(w, c + 0.1 * bw),
                    min(h, b + 0.4 * bh),
                ],
            )
            crop = im[y1:y2, x1:x2]
            scale = min(4.0, 640 / max(crop.shape[:2]))
            z = cv2.resize(
                crop,
                (
                    max(1, round(crop.shape[1] * scale)),
                    max(1, round(crop.shape[0] * scale)),
                ),
            )
            self.face.setScoreThreshold(0.55)
            self.face.setInputSize((z.shape[1], z.shape[0]))
            _, det = self.face.detect(z)
            found = []
            for f in det if det is not None else []:
                q = np.array([f[0], f[1], f[0] + f[2], f[1] + f[3]]) / scale + [
                    x1,
                    y1,
                    x1,
                    y1,
                ]
                if q[3] - q[1] > 0.34 * bh:
                    continue
                found.append(
                    dict(
                        kind="face",
                        score=float(f[-1]),
                        box=q.tolist(),
                        detector="yunet_guided_roi",
                        view="upper_person_region",
                    )
                )
            self.face.setScoreThreshold(self.face_threshold)
            if found:
                extra.extend(found)
            elif bh > 1.3 * bw:
                # Local privacy fallback from person geometry; never counted as
                # a successful face detection or allowed to expand to the torso.
                cx = (a + c) / 2
                head_h = min(0.22 * bh, 0.9 * bw)
                q = [
                    max(0, cx - 0.36 * bw),
                    b,
                    min(w, cx + 0.36 * bw),
                    min(h, b + head_h),
                ]
                extra.append(
                    dict(
                        kind="face",
                        score=g["score"],
                        box=q,
                        detector="person_head_geometry",
                        view="approximate_head_not_face_detection",
                    )
                )
        if vehicle_rois:
            todo = []
            for g in guides:
                if g["class_id"] not in [2, 5, 7] or g["score"] < 0.4:
                    continue
                a, b, c, d = g["box"]
                if d - b < 20 or c - a < 25:
                    continue
                if any(
                    a < sum(p["box"][::2]) / 2 < c and b < sum(p["box"][1::2]) / 2 < d
                    for p in plates
                ):
                    continue
                todo.append(g)
            for g in sorted(todo, key=lambda x: x["score"], reverse=True)[:4]:
                a, b, c, d = g["box"]
                bw, bh = c - a, d - b
                x1, y1, x2, y2 = map(
                    int,
                    [
                        max(0, a - 0.08 * bw),
                        max(0, b - 0.08 * bh),
                        min(w, c + 0.08 * bw),
                        min(h, d + 0.08 * bh),
                    ],
                )
                extra.extend(
                    self._plates(im[y1:y2, x1:x2], (x1, y1), "guided_vehicle_roi", True)
                )
        return nms(extra), guides


def padded(box, w, h, kind):
    """Tight object-specific margins, independent of model confidence."""
    b = np.asarray(box, float)
    center = (b[:2] + b[2:]) / 2
    half = (b[2:] - b[:2]) / 2 * (1.18 if kind == "face" else 1.12) + (
        3 if kind == "face" else 2
    )
    q = np.r_[center - half, center + half]
    q[[0, 2]] = np.clip(q[[0, 2]], 0, w)
    q[[1, 3]] = np.clip(q[[1, 3]], 0, h)
    return np.r_[np.floor(q[:2]), np.ceil(q[2:])].astype(int)
