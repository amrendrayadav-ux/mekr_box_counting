import json
import os
import time
from typing import Dict, List, Tuple

import cv2
import numpy as np

VIDEO_PATH = r"c:\Users\amren\Downloads\mekr_new_dataset\ch18_2026-12-05_1645-1745_main.mp4"
JSON_PATH = r"c:\Users\amren\Downloads\mekr_new_dataset\input_video_raw_detections_5fps (1).json"
OUT_VIDEO_PATH = r"c:\Users\amren\Downloads\mekr_new_dataset\ch18_20to30min_annotated_5fps.mp4"
OUT_SUMMARY_PATH = r"c:\Users\amren\Downloads\mekr_new_dataset\tracking_summary.json"

# Tracker & counting parameters
CONF_THRESH = 0.40
MAX_AGE = 6          # frames (1.2s at 5 fps)
MAX_DIST = 280.0     # pixels
MIN_HITS = 5         # minimum detections to count
START_Y_MIN = 1000   # must originate in lower pickup/approach zone
TRUCK_Y_MAX = 550    # must reach truck bed zone (y < 550)
TRUCK_X_MIN = 1150
TRUCK_X_MAX = 2200
MIN_UPWARD_DY = 500  # must move upward at least 500 px


def compute_iou(a: List[float], b: List[float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def center_of(box: List[float]) -> Tuple[float, float]:
    return (box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5


def run_tracking(frames: List[dict]) -> Tuple[Dict[int, List[dict]], List[dict]]:
    """
    Run velocity-predicted IoU+distance tracking over all 5 fps frames and
    detect box-loading events in real time as each track enters the truck zone.

    Returns:
        frame_annotations: mapping frame_number -> list of drawn track states
        counted_events: list of counted box-loading event summaries
    """
    active: List[dict] = []
    finished: List[dict] = []
    next_id = 1
    counted_events: List[dict] = []
    frame_annotations: Dict[int, List[dict]] = {}

    for fr in frames:
        fn = fr["frame_number"]
        dets = [d for d in fr["detections"] if d["confidence"] >= CONF_THRESH]

        # Predict next centroid for each active track
        preds = []
        for tr in active:
            obs = tr["obs"]
            cx, cy = center_of(obs[-1][1])
            if len(obs) >= 2:
                px, py = center_of(obs[-2][1])
                dt = max(1, obs[-1][0] - obs[-2][0])
                vx = (cx - px) / dt
                vy = (cy - py) / dt
                gap = fn - obs[-1][0]
                preds.append((cx + vx * gap * 0.7, cy + vy * gap * 0.7))
            else:
                preds.append((cx, cy))

        # Build candidate association pairs
        pairs = []
        for ti, tr in enumerate(active):
            last_box = tr["obs"][-1][1]
            pcx, pcy = preds[ti]
            for di, d in enumerate(dets):
                bb = [d["bbox"]["x1"], d["bbox"]["y1"], d["bbox"]["x2"], d["bbox"]["y2"]]
                cx, cy = center_of(bb)
                dist = float(np.hypot(cx - pcx, cy - pcy))
                iv = compute_iou(last_box, bb)
                if dist <= MAX_DIST or iv >= 0.10:
                    pairs.append((dist - iv * 150.0, ti, di, bb, d["confidence"]))

        pairs.sort(key=lambda x: x[0])
        matched_t, matched_d = set(), set()
        updated_this_frame = set()

        for _, ti, di, bb, conf in pairs:
            if ti in matched_t or di in matched_d:
                continue
            tr = active[ti]
            tr["obs"].append((fn, bb, conf))
            tr["last_fn"] = fn
            matched_t.add(ti)
            matched_d.add(di)
            updated_this_frame.add(tr["id"])

            # Check real-time loading count condition
            if not tr["counted"] and len(tr["obs"]) >= MIN_HITS:
                sx, sy = center_of(tr["obs"][0][1])
                cx, cy = center_of(bb)
                if (
                    sy > START_Y_MIN
                    and cy < TRUCK_Y_MAX
                    and TRUCK_X_MIN <= cx <= TRUCK_X_MAX
                    and (sy - cy) > MIN_UPWARD_DY
                ):
                    tr["counted"] = True
                    tr["counted_frame"] = fn
                    counted_events.append(
                        {
                            "load_index": len(counted_events) + 1,
                            "track_id": tr["id"],
                            "start_frame": tr["obs"][0][0],
                            "counted_frame": fn,
                            "timestamp": fr["timestamp"],
                            "start_center": [round(sx, 1), round(sy, 1)],
                            "counted_center": [round(cx, 1), round(cy, 1)],
                        }
                    )

        for di, d in enumerate(dets):
            if di not in matched_d:
                bb = [d["bbox"]["x1"], d["bbox"]["y1"], d["bbox"]["x2"], d["bbox"]["y2"]]
                tr = {
                    "id": next_id,
                    "obs": [(fn, bb, d["confidence"])],
                    "last_fn": fn,
                    "counted": False,
                    "counted_frame": None,
                }
                active.append(tr)
                updated_this_frame.add(next_id)
                next_id += 1

        # Record frame annotations for tracks visible in this frame
        ann_list = []
        for tr in active:
            if tr["id"] in updated_this_frame:
                trail = [center_of(o[1]) for o in tr["obs"][-15:]]
                sx, sy = center_of(tr["obs"][0][1])
                ann_list.append(
                    {
                        "id": tr["id"],
                        "bbox": tr["obs"][-1][1],
                        "conf": tr["obs"][-1][2],
                        "counted": tr["counted"],
                        "is_loading_candidate": (sy > START_Y_MIN),
                        "trail": trail,
                    }
                )
        frame_annotations[fn] = ann_list

        # Retire stale tracks
        still_active = []
        for tr in active:
            if fn - tr["last_fn"] <= MAX_AGE:
                still_active.append(tr)
            else:
                finished.append(tr)
        active = still_active

    finished.extend(active)
    return frame_annotations, counted_events


def render_video(frames: List[dict], frame_annotations: Dict[int, List[dict]], counted_events: List[dict]) -> None:
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {VIDEO_PATH}")

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(OUT_VIDEO_PATH, fourcc, 5.0, (w, h))

    # Map frame_number -> cumulative count & flash flag
    count_by_frame = {}
    flash_frames = set()
    ev_idx = 0
    total_events = len(counted_events)
    for fn in range(len(frames)):
        while ev_idx < total_events and counted_events[ev_idx]["counted_frame"] <= fn:
            cf = counted_events[ev_idx]["counted_frame"]
            for f_flash in range(cf, min(len(frames), cf + 6)):
                flash_frames.add(f_flash)
            ev_idx += 1
        count_by_frame[fn] = ev_idx

    start_orig = frames[0]["original_frame_number"]
    stride = frames[1]["original_frame_number"] - start_orig
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_orig)

    t0 = time.time()
    for i, fr in enumerate(frames):
        ret, img = cap.read()
        if not ret:
            break

        # Advance (stride - 1) frames cleanly without full decode using grab()
        for _ in range(stride - 1):
            cap.grab()

        fn = fr["frame_number"]

        # Draw truck loading zone boundary
        cv2.rectangle(
            img,
            (TRUCK_X_MIN, 0),
            (TRUCK_X_MAX, TRUCK_Y_MAX),
            (255, 255, 0),
            3,
        )
        cv2.putText(
            img,
            "TRUCK LOADING ZONE",
            (TRUCK_X_MIN + 15, TRUCK_Y_MAX - 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 0),
            2,
            cv2.LINE_AA,
        )

        # Draw tracked boxes
        for ann in frame_annotations.get(fn, []):
            x1, y1, x2, y2 = [int(round(v)) for v in ann["bbox"]]
            if ann["counted"]:
                color = (0, 220, 0)
                status = "LOADED"
            elif ann["is_loading_candidate"]:
                color = (0, 255, 255)
                status = "LOADING"
            else:
                color = (0, 140, 255)
                status = "IGNORED"

            cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)

            # Trajectory trail
            pts = np.array([(int(round(px)), int(round(py))) for px, py in ann["trail"]], dtype=np.int32)
            if len(pts) >= 2:
                cv2.polylines(img, [pts], False, color, 3)

            label = f"ID {ann['id']} [{status}] {ann['conf']:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
            ty = max(th + 10, y1 - 8)
            cv2.rectangle(img, (x1, ty - th - 8), (x1 + tw + 10, ty + 4), color, -1)
            cv2.putText(img, label, (x1 + 5, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2, cv2.LINE_AA)

        # Draw HUD overlay (top-left, below camera timestamp)
        cur_count = count_by_frame[fn]
        cv2.rectangle(img, (30, 85), (690, 235), (20, 20, 20), -1)
        cv2.rectangle(img, (30, 85), (690, 235), (0, 220, 0), 3)
        cv2.putText(
            img,
            f"BOXES LOADED: {cur_count}",
            (50, 145),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.5,
            (0, 255, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            img,
            f"Time: {fr['timestamp'][:10]} | Frame: {fn+1}/{len(frames)} (5 fps)",
            (50, 205),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (230, 230, 230),
            2,
            cv2.LINE_AA,
        )

        if fn in flash_frames:
            cv2.rectangle(img, (720, 85), (1080, 165), (0, 200, 0), -1)
            cv2.putText(
                img,
                "+1 LOADED!",
                (745, 140),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.3,
                (0, 0, 0),
                3,
                cv2.LINE_AA,
            )

        out.write(img)

    cap.release()
    out.release()
    print(f"Rendered {len(frames)} frames to {OUT_VIDEO_PATH} in {time.time() - t0:.1f}s")


def main() -> None:
    t0 = time.time()
    with open(JSON_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    frames = data["frames"]

    frame_annotations, counted_events = run_tracking(frames)
    print(f"Tracking complete in {time.time() - t0:.2f}s | Boxes Loaded: {len(counted_events)}")

    summary = {
        "video_path": VIDEO_PATH,
        "detections_json": JSON_PATH,
        "output_video": OUT_VIDEO_PATH,
        "fps": 5.0,
        "total_frames": len(frames),
        "ground_truth_count": 51,
        "predicted_count": len(counted_events),
        "events": counted_events,
    }
    with open(OUT_SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary to {OUT_SUMMARY_PATH}")

    render_video(frames, frame_annotations, counted_events)


if __name__ == "__main__":
    main()
