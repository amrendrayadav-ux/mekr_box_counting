# MEKR Box Counting (`mekr_box_counting`)

Live **5 FPS** warehouse box-loading detection, tracking, and counting pipeline using YOLOv11n (`best.pt`).

## Features
- **Live 5 FPS Inference**: Samples live RTSP/camera/video streams at 5 fps without saving full annotated videos.
- **External ROI Config (`roi_config.json`)**: Configurable Truck Loading Zone, approach zone, and tracker thresholds with automatic resolution scaling and 5-second hot-reload.
- **Velocity-Predicted Tracker & Loading Rule**: Counts a box once when it originates in the lower pickup zone (`y > 1000`), moves upward (`> 500 px`), and enters the Truck Loading Zone (`≥ 5` hits). Rejects stationary and sideways-moving boxes.
- **IST Daily Cumulative Logs (`Asia/Kolkata`, UTC+05:30)**: Writes per-event JSONL & CSV logs (`logs/counts_YYYY-MM-DD.*`) with daily cumulative counts that reset at midnight IST and resume across restarts.
- **Annotated Event Screenshots**: Saves an annotated JPEG (`snapshots/YYYY-MM-DD/`) only when a box is counted.
- **Time-Range Count Query**: Query total boxes loaded across any IST start/end window.

## Files
- `live_box_counter.py` — Live 5 FPS production counter, IST logger, screenshot saver, and range query CLI.
- `roi_config.json` — Configurable Truck Loading Zone ROI and tracker/counting parameters.
- `best.pt` — Trained YOLOv11n weights (`individualboxontheshoulderorinairbutnotintruck.`).
- `PRODUCTION_PROMPT.md` — Full production deployment prompt and algorithm specification.
- `track_and_count.py` — Offline evaluation & annotated video renderer for validation clips.
- `demo_videos/` — 30-second 5 FPS annotated demo clips showing live tracking and counting.

## Quickstart
```bash
pip install -r requirements.txt

# Run live on an RTSP stream or video at 5 fps
python live_box_counter.py --source "rtsp://<camera-url>" --model best.pt --config roi_config.json

# Query total boxes loaded in an IST time range
python live_box_counter.py --query "2026-12-08 10:00:00" "2026-12-08 18:00:00"
```
