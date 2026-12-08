# Live 5 FPS Box Loading Counter — Production Prompt & Architecture Spec

Use the prompt below to deploy or instruct an engineering/coding agent to set up the live 5 FPS box-loading counting service in production.

---

## Full Production Prompt

> **Task:** Deploy a live **5 FPS** warehouse box-loading counting pipeline using our trained YOLOv11n model (`best.pt`, class `0: individualboxontheshoulderorinairbutnotintruck.`) without generating or saving any annotated video.
>
> ### 1. Live 5 FPS Ingestion & Inference
> - Connect to the live CCTV stream (RTSP URL or camera feed, typically 25 fps).
> - Sample frames at **5 fps** (`stride = round(native_fps / 5.0)`, e.g. process 1 out of every 5 frames, with automatic RTSP reconnect on drop).
> - Run YOLO inference on each sampled frame with `conf >= 0.40`.
> - **Do NOT render or store any output video.**
>
> ### 2. External Configurable ROI (`roi_config.json`)
> Load all spatial zones and thresholds from an external `roi_config.json` file (with hot-reload every 5 seconds and automatic coordinate scaling from the `2560×1440` reference resolution):
> - `truck_loading_zone`: `x_min=1150, y_min=0, x_max=2200, y_max=550`
> - `approach_zone`: `start_y_min=1000`
> - `counting_rules`: `min_hits=5`, `min_upward_dy=500`
> - `tracker`: `conf_thresh=0.40`, `max_age_frames=6` (1.2 s at 5 fps), `max_dist_px=280.0`, `min_iou=0.10`, `iou_weight=150.0`, `velocity_damping=0.7`
>
> ### 3. Tracking & Counting Algorithm
> 1. **Filter Detections**: Keep detections with `confidence >= conf_thresh` (`0.40`).
> 2. **Velocity-Predicted Association**:
>    - For each active track, predict its next centroid `(pcx, pcy)` using its last two observations `(cx + vx * gap * 0.7, cy + vy * gap * 0.7)`.
>    - Match current detections to active tracks greedily by minimum cost `dist - 150.0 * IoU`, where `dist <= 280 px` or `IoU >= 0.10`.
>    - Retire tracks unseen for more than `max_age_frames = 6` frames (1.2 s).
> 3. **Real-Time Loading Count Trigger**:
>    Count a track **once** (`counted = True`) at the exact frame where all 4 conditions hold:
>    - `len(track.obs) >= 5` (at least 1.0 s of consistent tracking)
>    - `start_center_y > 1000` (box originated in the lower pickup/approach area)
>    - `x_min <= current_center_x <= x_max` and `y_min <= current_center_y < y_max` (box has entered the configurable Truck Loading Zone ROI)
>    - `start_center_y - current_center_y > 500` (net upward travel into the truck)
>    - Any stationary box, sideways movement, or short false-positive blip is ignored.
>
> ### 4. Event Outputs (IST Daily Logs + Annotated Screenshot on Count)
> Whenever a box is counted:
> 1. **Annotated Screenshot**: Save a JPEG of that exact frame (`snapshots/YYYY-MM-DD/load_YYYYMMDD_HHMMSS_id<track_id>_cnt<daily_count>.jpg`) with:
>    - Truck Loading Zone ROI box
>    - Green bounding box + track ID + confidence + `[COUNTED #N]`
>    - Full trajectory trail from pickup to truck
>    - HUD overlay with **IST timestamp** and **daily cumulative count**
> 2. **IST Daily Cumulative Logs (`Asia/Kolkata`, UTC+05:30)**:
>    - Append each event to `logs/counts_YYYY-MM-DD.jsonl` and `logs/counts_YYYY-MM-DD.csv` with `ist_timestamp`, `ist_readable`, `date_ist`, `daily_cumulative_count`, `track_id`, `confidence`, `hits`, `start_center`, `counted_center`, and `screenshot_path`.
>    - Maintain a **daily cumulative counter** that resets at `00:00:00 IST` each day and resumes from the last logged count if the service restarts mid-day.
> 3. **Time-Range Total Query**:
>    - Provide `query_count_range(log_dir, start_ist, end_ist)` (and CLI `--query "YYYY-MM-DD HH:MM:SS" "YYYY-MM-DD HH:MM:SS"`) to sum all counted events across any IST date/time range.
