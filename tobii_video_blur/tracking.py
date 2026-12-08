"""Bounded bidirectional propagation of baseline masks."""

import cv2
import numpy as np
from detectors import iou


def step_tracks(tracks, prev, current, width, height):
    if not tracks:
        return []
    # Flow uses 640x360 images. Track dimensions are bounded by the anchor box.
    sx, sy = prev.shape[1] / width, prev.shape[0] / height
    points = []
    for tr in tracks:
        b = np.array(tr["box"]) * [sx, sy, sx, sy]
        xs = np.linspace(b[0] + 0.5, b[2] - 0.5, 4)
        ys = np.linspace(b[1] + 0.5, b[3] - 0.5, 4)
        points.extend((x, y) for y in ys for x in xs)
    p = np.array(points, np.float32).reshape(-1, 1, 2)
    q, ok, err = cv2.calcOpticalFlowPyrLK(
        prev, current, p, None, winSize=(21, 21), maxLevel=3
    )
    result = []
    if q is not None:
        back, bok, berr = cv2.calcOpticalFlowPyrLK(
            current, prev, q, None, winSize=(21, 21), maxLevel=3
        )
        good = (
            (ok[:, 0] > 0)
            & (bok[:, 0] > 0)
            & (err[:, 0] < 35)
            & (np.linalg.norm(back[:, 0] - p[:, 0], axis=1) < 1.8)
            & np.isfinite(q[:, 0]).all(1)
        )
    else:
        good = np.zeros(len(p), bool)
    for j, tr in enumerate(tracks):
        tt = dict(tr)
        g = good[j * 16 : (j + 1) * 16]
        a = p[j * 16 : (j + 1) * 16, 0]
        b = q[j * 16 : (j + 1) * 16, 0] if q is not None else a
        if g.sum() >= 4:
            delta = np.median(b[g] - a[g], axis=0) / [sx, sy]
            d0 = np.linalg.norm(a[g] - np.median(a[g], axis=0), axis=1)
            d1 = np.linalg.norm(b[g] - np.median(b[g], axis=0), axis=1)
            valid = d0 > 1
            scale = (
                float(np.clip(np.median(d1[valid] / d0[valid]), 0.9, 1.1))
                if valid.any()
                else 1.0
            )
            box = np.array(tr["box"])
            center = (box[:2] + box[2:]) / 2 + delta
            size = (box[2:] - box[:2]) * scale
            anchor = np.array(tr["anchor_size"])
            size = np.clip(size, 0.75 * anchor, 1.25 * anchor)
            tt["box"] = np.r_[center - size / 2, center + size / 2]
            tt["bad"] = 0
        else:
            tt["bad"] = tr["bad"] + 1
        if tt["bad"] <= 2:
            result.append(tt)
    return result


def block_masks(buffer, det):
    n = len(buffer)
    out = [[] for _ in buffer]
    fail = []
    h, w = buffer[0][1].shape[:2]
    gray = [
        cv2.resize(cv2.cvtColor(b[1], cv2.COLOR_BGR2GRAY), (640, 360)) for b in buffer
    ]
    positions = {b[0]: j for j, b in enumerate(buffer)}
    for a in [det[i] for i in positions if i in det]:
        origin = positions[a["frame_idx"]]
        for direction, order in [
            ("forward", range(origin, n)),
            ("backward", range(origin, -1, -1)),
        ]:
            tracks = [
                dict(
                    d,
                    box=np.array(d["box"]),
                    anchor_frame=a["frame_idx"],
                    anchor_size=np.array(d["box"][2:]) - d["box"][:2],
                    bad=0,
                    direction=direction,
                )
                for d in a["detections"]
            ]
            prev = None
            for j in order:
                if prev is not None:
                    tracks = step_tracks(tracks, gray[prev], gray[j], w, h)
                    fail.extend(
                        dict(
                            output_frame_idx=buffer[j][0],
                            kind=t["kind"],
                            direction=direction,
                        )
                        for t in tracks
                        if t["bad"]
                    )
                out[j].extend(dict(t) for t in tracks)
                prev = j
    final = []
    for j, items in enumerate(out):
        chosen = []
        idx = buffer[j][0]
        for d in sorted(
            items,
            key=lambda x: (
                abs(idx - x["anchor_frame"]),
                "geometry" in x["detector"],
                -x["score"],
            ),
        ):
            if any(
                d["kind"] == q["kind"] and iou(d["box"], q["box"]) > 0.35
                for q in chosen
            ):
                continue
            assert np.all(
                np.array(d["box"][2:]) - d["box"][:2]
                <= 1.25001 * np.array(d["anchor_size"])
            )
            chosen.append(d)
        final.append(chosen)
    return final, fail
