"""
Live 5 FPS Box Loading Counter (Production)
-------------------------------------------
- Ingests a live RTSP/camera/video stream sampled at 5 fps.
- Runs YOLO detection (no annotated video is written).
- Tracks boxes with velocity-predicted IoU + centroid distance.
- Counts a box once when it originates in the approach zone, moves upward,
  and enters the configurable Truck Loading Zone ROI (from roi_config.json).
- Saves:
    1) Daily IST (Asia/Kolkata) cumulative logs (JSONL + CSV).
    2) An annotated JPEG screenshot of the exact frame when a box is counted.
- Includes a time-range query function & CLI flag to compute total counts
  for any IST start/end window.
"""

import argparse
import csv
import json
import os
import time
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    from zoneinfo import ZoneInfo
    IST_TZ = ZoneInfo("Asia/Kolkata")
except Exception:
    IST_TZ = timezone(timedelta(hours=5, minutes=30))


def now_ist() -> datetime:
    return datetime.now(IST_TZ)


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


class ROIConfigManager:
    """Loads and hot-reloads roi_config.json, scaling coordinates to frame size."""

    def __init__(self, config_path: str):
        self.config_path = config_path
        self._last_mtime: float = 0.0
        self._last_check: float = 0.0
        self.raw: dict = {}
        self.reload(force=True)

    def reload(self, force: bool = False) -> None:
        now = time.time()
        hot_sec = float(self.raw.get("hot_reload_seconds", 5.0)) if self.raw else 5.0
        if not force and (now - self._last_check) < hot_sec:
            return
        self._last_check = now
        mtime = os.path.getmtime(self.config_path)
        if force or mtime != self._last_mtime:
            with open(self.config_path, "r", encoding="utf-8") as f:
                self.raw = json.load(f)
            self._last_mtime = mtime

    def scaled_for(self, frame_w: int, frame_h: int) -> dict:
        self.reload()
        ref = self.raw["reference_resolution"]
        sx = frame_w / float(ref["width"])
        sy = frame_h / float(ref["height"])
        zone = self.raw["truck_loading_zone"]
        return {
            "x_min": int(round(zone["x_min"] * sx)),
            "y_min": int(round(zone["y_min"] * sy)),
            "x_max": int(round(zone["x_max"] * sx)),
            "y_max": int(round(zone["y_max"] * sy)),
            "start_y_min": float(self.raw["approach_zone"]["start_y_min"]) * sy,
            "min_hits": int(self.raw["counting_rules"]["min_hits"]),
            "min_upward_dy": float(self.raw["counting_rules"]["min_upward_dy"]) * sy,
            "conf_thresh": float(self.raw["tracker"]["conf_thresh"]),
            "max_age": int(self.raw["tracker"]["max_age_frames"]),
            "max_dist": float(self.raw["tracker"]["max_dist_px"]) * ((sx + sy) * 0.5),
            "min_iou": float(self.raw["tracker"]["min_iou"]),
            "iou_weight": float(self.raw["tracker"]["iou_weight"]),
            "vel_damp": float(self.raw["tracker"]["velocity_damping"]),
        }


class BoxLoadingTracker:
    """Stateful 5 FPS tracker and real-time box-loading counter."""

    def __init__(self):
        self.active: List[dict] = []
        self.next_id: int = 1
        self.frame_idx: int = 0

    def update(self, detections: List[dict], cfg: dict) -> List[dict]:
        """
        Process one 5 FPS frame's detections.

        Args:
            detections: list of {"bbox": [x1, y1, x2, y2], "confidence": float}
            cfg: scaled config dict from ROIConfigManager.scaled_for(w, h)

        Returns:
            List of newly counted track dicts for this frame.
        """
        fn = self.frame_idx
        self.frame_idx += 1

        dets = [d for d in detections if d["confidence"] >= cfg["conf_thresh"]]

        # Velocity-predicted centroids for active tracks
        preds = []
        for tr in self.active:
            obs = tr["obs"]
            cx, cy = center_of(obs[-1][1])
            if len(obs) >= 2:
                px, py = center_of(obs[-2][1])
                dt = max(1, obs[-1][0] - obs[-2][0])
                gap = fn - obs[-1][0]
                vx = (cx - px) / dt
                vy = (cy - py) / dt
                preds.append((cx + vx * gap * cfg["vel_damp"], cy + vy * gap * cfg["vel_damp"]))
            else:
                preds.append((cx, cy))

        # Greedy minimum-cost association
        pairs = []
        for ti, tr in enumerate(self.active):
            last_box = tr["obs"][-1][1]
            pcx, pcy = preds[ti]
            for di, d in enumerate(dets):
                bb = d["bbox"]
                cx, cy = center_of(bb)
                dist = float(np.hypot(cx - pcx, cy - pcy))
                iv = compute_iou(last_box, bb)
                if dist <= cfg["max_dist"] or iv >= cfg["min_iou"]:
                    pairs.append((dist - iv * cfg["iou_weight"], ti, di, bb, d["confidence"]))

        pairs.sort(key=lambda x: x[0])
        matched_t, matched_d = set(), set()
        newly_counted: List[dict] = []

        for _, ti, di, bb, conf in pairs:
            if ti in matched_t or di in matched_d:
                continue
            tr = self.active[ti]
            tr["obs"].append((fn, bb, conf))
            tr["last_fn"] = fn
            matched_t.add(ti)
            matched_d.add(di)

            if not tr["counted"] and len(tr["obs"]) >= cfg["min_hits"]:
                sx, sy = center_of(tr["obs"][0][1])
                cx, cy = center_of(bb)
                if (
                    sy > cfg["start_y_min"]
                    and cfg["y_min"] <= cy < cfg["y_max"]
                    and cfg["x_min"] <= cx <= cfg["x_max"]
                    and (sy - cy) > cfg["min_upward_dy"]
                ):
                    tr["counted"] = True
                    tr["counted_frame"] = fn
                    newly_counted.append(tr)

        for di, d in enumerate(dets):
            if di not in matched_d:
                self.active.append(
                    {
                        "id": self.next_id,
                        "obs": [(fn, d["bbox"], d["confidence"])],
                        "last_fn": fn,
                        "counted": False,
                        "counted_frame": None,
                    }
                )
                self.next_id += 1

        # Retire stale tracks
        self.active = [tr for tr in self.active if (fn - tr["last_fn"]) <= cfg["max_age"]]
        return newly_counted


class ISTDailyLogger:
    """
    Logs counted events with IST timestamps and daily cumulative counts,
    and saves annotated screenshots on count events.
    """

    def __init__(self, log_dir: str = "logs", snapshot_dir: str = "snapshots"):
        self.log_dir = log_dir
        self.snapshot_dir = snapshot_dir
        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(self.snapshot_dir, exist_ok=True)
        self._current_date: Optional[str] = None
        self._daily_count: int = 0
        self._sync_day(now_ist().strftime("%Y-%m-%d"))

    def _jsonl_path(self, date_str: str) -> str:
        return os.path.join(self.log_dir, f"counts_{date_str}.jsonl")

    def _csv_path(self, date_str: str) -> str:
        return os.path.join(self.log_dir, f"counts_{date_str}.csv")

    def _sync_day(self, date_str: str) -> None:
        if self._current_date == date_str:
            return
        self._current_date = date_str
        jpath = self._jsonl_path(date_str)
        if os.path.isfile(jpath):
            last_count = 0
            with open(jpath, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        last_count = json.loads(line)["daily_cumulative_count"]
            self._daily_count = last_count
        else:
            self._daily_count = 0

    def log_event(
        self,
        frame_bgr: np.ndarray,
        track: dict,
        cfg: dict,
        event_dt_ist: Optional[datetime] = None,
    ) -> dict:
        dt = event_dt_ist or now_ist()
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=IST_TZ)
        else:
            dt = dt.astimezone(IST_TZ)

        date_str = dt.strftime("%Y-%m-%d")
        self._sync_day(date_str)
        self._daily_count += 1
        cum_count = self._daily_count

        # Annotate screenshot of the counted frame
        shot = frame_bgr.copy()
        cv2.rectangle(
            shot,
            (cfg["x_min"], cfg["y_min"]),
            (cfg["x_max"], cfg["y_max"]),
            (255, 255, 0),
            3,
        )
        cv2.putText(
            shot,
            "TRUCK LOADING ZONE",
            (cfg["x_min"] + 12, max(35, cfg["y_max"] - 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 0),
            2,
            cv2.LINE_AA,
        )

        # Draw trajectory trail & bounding box
        pts = np.array(
            [(int(round(center_of(o[1])[0])), int(round(center_of(o[1])[1]))) for o in track["obs"]],
            dtype=np.int32,
        )
        if len(pts) >= 2:
            cv2.polylines(shot, [pts], False, (0, 220, 0), 3)

        x1, y1, x2, y2 = [int(round(v)) for v in track["obs"][-1][1]]
        conf = track["obs"][-1][2]
        cv2.rectangle(shot, (x1, y1), (x2, y2), (0, 220, 0), 3)
        lbl = f"ID {track['id']} [COUNTED #{cum_count}] {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        ty = max(th + 10, y1 - 8)
        cv2.rectangle(shot, (x1, ty - th - 8), (x1 + tw + 10, ty + 4), (0, 220, 0), -1)
        cv2.putText(shot, lbl, (x1 + 5, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)

        # HUD with IST timestamp and daily cumulative count
        ist_str = dt.strftime("%Y-%m-%d %H:%M:%S IST")
        cv2.rectangle(shot, (30, 85), (720, 215), (20, 20, 20), -1)
        cv2.rectangle(shot, (30, 85), (720, 215), (0, 220, 0), 3)
        cv2.putText(
            shot,
            f"DAILY LOADED: {cum_count}",
            (50, 145),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.4,
            (0, 255, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            shot,
            f"{ist_str} | Track ID: {track['id']}",
            (50, 195),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (230, 230, 230),
            2,
            cv2.LINE_AA,
        )

        day_snap_dir = os.path.join(self.snapshot_dir, date_str)
        os.makedirs(day_snap_dir, exist_ok=True)
        shot_name = f"load_{dt.strftime('%Y%m%d_%H%M%S')}_id{track['id']}_cnt{cum_count}.jpg"
        shot_path = os.path.join(day_snap_dir, shot_name)
        cv2.imwrite(shot_path, shot)

        sx, sy = center_of(track["obs"][0][1])
        cx, cy = center_of(track["obs"][-1][1])
        record = {
            "ist_timestamp": dt.isoformat(),
            "ist_readable": dt.strftime("%Y-%m-%d %H:%M:%S"),
            "date_ist": date_str,
            "daily_cumulative_count": cum_count,
            "track_id": track["id"],
            "confidence": round(float(conf), 4),
            "hits": len(track["obs"]),
            "start_center": [round(sx, 1), round(sy, 1)],
            "counted_center": [round(cx, 1), round(cy, 1)],
            "screenshot_path": shot_path,
        }

        with open(self._jsonl_path(date_str), "a", encoding="utf-8") as fj:
            fj.write(json.dumps(record) + "\n")

        cpath = self._csv_path(date_str)
        write_hdr = not os.path.isfile(cpath)
        with open(cpath, "a", newline="", encoding="utf-8") as fc:
            writer = csv.DictWriter(fc, fieldnames=list(record.keys()))
            if write_hdr:
                writer.writeheader()
            writer.writerow(record)

        return record


def query_count_range(log_dir: str, start_ist: str, end_ist: str) -> dict:
    """
    Calculate total boxes loaded between start_ist and end_ist (inclusive).
    Format: 'YYYY-MM-DD HH:MM:SS' (IST).
    """
    t_start = datetime.strptime(start_ist, "%Y-%m-%d %H:%M:%S").replace(tzinfo=IST_TZ)
    t_end = datetime.strptime(end_ist, "%Y-%m-%d %H:%M:%S").replace(tzinfo=IST_TZ)

    total = 0
    per_day: Dict[str, int] = {}
    cur_date = t_start.date()
    while cur_date <= t_end.date():
        dstr = cur_date.strftime("%Y-%m-%d")
        jpath = os.path.join(log_dir, f"counts_{dstr}.jsonl")
        if os.path.isfile(jpath):
            with open(jpath, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    ev_dt = datetime.fromisoformat(rec["ist_timestamp"])
                    if t_start <= ev_dt <= t_end:
                        total += 1
                        per_day[dstr] = per_day.get(dstr, 0) + 1
        cur_date += timedelta(days=1)

    return {
        "start_ist": start_ist,
        "end_ist": end_ist,
        "total_count": total,
        "per_day_counts": per_day,
    }


def run_live_stream(
    source: str,
    model_path: str,
    config_path: str,
    log_dir: str = "logs",
    snapshot_dir: str = "snapshots",
    target_fps: float = 5.0,
) -> None:
    from ultralytics import YOLO

    model = YOLO(model_path)
    roi_mgr = ROIConfigManager(config_path)
    tracker = BoxLoadingTracker()
    logger = ISTDailyLogger(log_dir=log_dir, snapshot_dir=snapshot_dir)

    src = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open stream/source: {source}")

    native_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    stride = max(1, int(round(native_fps / target_fps)))
    min_interval = 1.0 / target_fps
    last_infer_t = 0.0
    frame_counter = 0

    print(f"Live 5 FPS counter started | source={source} | native_fps={native_fps} | stride={stride}")
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                if isinstance(src, str) and src.startswith(("rtsp://", "http://", "https://")):
                    print("Stream interrupted — reconnecting in 2s...")
                    cap.release()
                    time.sleep(2.0)
                    cap = cv2.VideoCapture(src)
                    continue
                break

            frame_counter += 1
            if (frame_counter - 1) % stride != 0:
                continue

            now_t = time.time()
            if (now_t - last_infer_t) < min_interval * 0.85:
                continue
            last_infer_t = now_t

            h, w = frame.shape[:2]
            cfg = roi_mgr.scaled_for(w, h)

            res = model.predict(frame, conf=cfg["conf_thresh"], verbose=False)[0]
            dets = []
            if res.boxes is not None and len(res.boxes) > 0:
                for box, conf in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()):
                    dets.append({"bbox": box.tolist(), "confidence": float(conf)})

            counted = tracker.update(dets, cfg)
            for tr in counted:
                rec = logger.log_event(frame, tr, cfg)
                print(
                    f"[{rec['ist_readable']} IST] +1 LOADED | "
                    f"Daily Total: {rec['daily_cumulative_count']} | "
                    f"Track ID: {rec['track_id']} | Shot: {rec['screenshot_path']}"
                )
    finally:
        cap.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Live 5 FPS Box Loading Counter")
    parser.add_argument("--source", type=str, help="RTSP URL, camera index, or video path")
    parser.add_argument("--model", type=str, default="best.pt", help="Path to YOLO weights")
    parser.add_argument("--config", type=str, default="roi_config.json", help="Path to ROI config JSON")
    parser.add_argument("--log-dir", type=str, default="logs")
    parser.add_argument("--snapshot-dir", type=str, default="snapshots")
    parser.add_argument("--query", nargs=2, metavar=("START_IST", "END_IST"), help="Query total count in IST range")
    args = parser.parse_args()

    if args.query:
        res = query_count_range(args.log_dir, args.query[0], args.query[1])
        print(json.dumps(res, indent=2))
    elif args.source:
        run_live_stream(args.source, args.model, args.config, args.log_dir, args.snapshot_dir)
    else:
        parser.print_help()
