"""Pixelation followed by Gaussian blur; coordinates refer to native pixels."""

import cv2
import numpy as np


def exact_blur(im, boxes):
    dest = im.copy()
    for kind, box in boxes:
        x1, y1, x2, y2 = np.rint(box).astype(int)
        x1, x2 = np.clip([x1, x2], 0, im.shape[1])
        y1, y2 = np.clip([y1, y2], 0, im.shape[0])
        if x2 <= x1 or y2 <= y1:
            continue
        roi = dest[y1:y2, x1:x2]
        tiny = (3, 2) if kind == "plate" else (6, 6)
        dest[y1:y2, x1:x2] = cv2.GaussianBlur(
            cv2.resize(
                cv2.resize(roi, tiny, interpolation=cv2.INTER_AREA), (x2 - x1, y2 - y1)
            ),
            (15, 15),
            4,
        )
    return dest


def validate_masks(masks, duration, w, h):
    for m in masks:
        assert m["kind"] in ["face", "plate"]
        assert 0 <= m["start_s"] < m["end_s"] <= duration + 0.05
        k = m["keyframes"]
        assert k and k[0]["time_s"] <= m["start_s"] and k[-1]["time_s"] >= m["end_s"]
        assert all(k[i]["time_s"] < k[i + 1]["time_s"] for i in range(len(k) - 1))
        for r in k:
            a = r["box"]
            assert len(a) == 4 and 0 <= a[0] < a[2] <= w and 0 <= a[1] < a[3] <= h
