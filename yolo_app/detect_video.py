from __future__ import annotations

from collections import defaultdict, deque
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Any, Callable

import cv2
import numpy as np
import pandas as pd
import supervision as sv
from ultralytics import YOLO
from ultralytics.trackers.byte_tracker import BYTETracker, STrack
from ultralytics.utils import IterableSimpleNamespace, YAML
import ultralytics

try:
    from yolo_app.model_loader import VEHICLE_CLASSES, get_model_info, load_model
    from yolo_app.utils import (
        aggregate_traffic_metrics,
        compute_unique_vehicle_summary,
        compute_vehicle_tracks_table,
    )
except ImportError:
    from model_loader import VEHICLE_CLASSES, get_model_info, load_model
    from utils import (
        aggregate_traffic_metrics,
        compute_unique_vehicle_summary,
        compute_vehicle_tracks_table,
    )


class ByteTrackEngine:
    """
    Unified ByteTrack wrapper compatible with both supervision (<0.27 sv.ByteTrack)
    and modern supervision (>=0.27) + Ultralytics BYTETracker.
    Each video processing session owns an isolated tracker instance.
    """

    def __init__(self, frame_rate: int = 25, conf_threshold: float = 0.45) -> None:
        self.frame_rate = max(1, int(frame_rate))
        self.conf_threshold = float(conf_threshold)
        self._sv_tracker = None
        self._ultra_tracker = None

        if hasattr(sv, "ByteTrack"):
            try:
                self._sv_tracker = sv.ByteTrack(frame_rate=self.frame_rate)
            except TypeError:
                self._sv_tracker = sv.ByteTrack()
        else:
            STrack.reset_id()
            cfg_path = Path(ultralytics.__file__).parent / "cfg" / "trackers" / "bytetrack.yaml"
            cfg_dict = YAML.load(cfg_path)
            cfg_dict["track_high_thresh"] = min(0.25, max(0.1, self.conf_threshold * 0.8))
            cfg_dict["track_low_thresh"] = 0.08
            cfg_dict["new_track_thresh"] = min(0.25, max(0.1, self.conf_threshold * 0.8))
            cfg_dict["track_buffer"] = max(30, self.frame_rate)
            cfg = IterableSimpleNamespace(**cfg_dict)
            self._ultra_tracker = BYTETracker(args=cfg)

    def update(self, yolo_result: Any, frame: np.ndarray, conf_filter: float = 0.45) -> sv.Detections:
        """Update tracker with a single frame's Ultralytics Result and return sv.Detections."""
        h, w = frame.shape[:2]

        if self._sv_tracker is not None:
            detections = sv.Detections.from_ultralytics(yolo_result)
            if hasattr(detections, "confidence") and detections.confidence is not None:
                detections = detections[detections.confidence >= conf_filter]
            tracked = self._sv_tracker.update_with_detections(detections)
            if hasattr(tracked, "xyxy") and len(tracked.xyxy) > 0:
                tracked.xyxy = np.clip(tracked.xyxy, [0, 0, 0, 0], [w - 1, h - 1, w - 1, h - 1])
            return tracked

        # Ultralytics BYTETracker path (for supervision >= 0.27)
        boxes = getattr(yolo_result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return sv.Detections.empty()

        det_np = boxes.cpu().numpy()
        tracks = self._ultra_tracker.update(det_np, img=frame)
        if tracks is None or len(tracks) == 0:
            return sv.Detections.empty()

        # tracks columns: [x1, y1, x2, y2, track_id, score, cls, idx]
        scores = tracks[:, 5].astype(np.float32)
        keep = scores >= conf_filter
        tracks = tracks[keep]
        if len(tracks) == 0:
            return sv.Detections.empty()

        xyxy = np.clip(tracks[:, :4].astype(np.float32), [0, 0, 0, 0], [w - 1, h - 1, w - 1, h - 1])
        tracker_ids = tracks[:, 4].astype(int)
        confidences = tracks[:, 5].astype(np.float32)
        class_ids = tracks[:, 6].astype(int)

        return sv.Detections(
            xyxy=xyxy,
            confidence=confidences,
            class_id=class_ids,
            tracker_id=tracker_ids,
        )


class SpeedEstimator:
    """
    Estimates per-vehicle speed (km/h) from bottom-center bounding-box displacement
    over a rolling temporal window with Exponential Moving Average (EMA) smoothing.
    """

    def __init__(
        self,
        fps: float = 25.0,
        meters_per_pixel: float = 0.05,
        ema_alpha: float = 0.35,
        max_speed_kmh: float = 160.0,
    ) -> None:
        self.fps = max(1.0, float(fps))
        self.meters_per_pixel = max(0.001, float(meters_per_pixel))
        self.ema_alpha = float(ema_alpha)
        self.max_speed_kmh = float(max_speed_kmh)
        self.window_frames = max(4, int(round(self.fps * 0.5)))
        self._history: dict[int, deque[tuple[int, float, float]]] = defaultdict(
            lambda: deque(maxlen=self.window_frames)
        )
        self._smoothed_speed: dict[int, float] = {}

    def update(self, frame_idx: int, detections: sv.Detections) -> list[float]:
        """Update positions for current detections and return estimated speed (km/h) per object."""
        if detections is None or len(detections) == 0:
            return []

        xyxy = detections.xyxy
        tracker_ids = (
            detections.tracker_id
            if getattr(detections, "tracker_id", None) is not None
            else [None] * len(xyxy)
        )

        speeds: list[float] = []
        for box, raw_tid in zip(xyxy, tracker_ids):
            if raw_tid is None or (isinstance(raw_tid, float) and math.isnan(raw_tid)):
                speeds.append(0.0)
                continue

            tid = int(raw_tid)
            x1, y1, x2, y2 = map(float, box)
            # Bottom-center anchor point on road plane
            anchor_x = 0.5 * (x1 + x2)
            anchor_y = y2

            hist = self._history[tid]
            hist.append((frame_idx, anchor_x, anchor_y))

            if len(hist) < 2:
                speeds.append(self._smoothed_speed.get(tid, 0.0))
                continue

            f0, x0, y0 = hist[0]
            df = frame_idx - f0
            if df <= 0:
                speeds.append(self._smoothed_speed.get(tid, 0.0))
                continue

            delta_px = math.hypot(anchor_x - x0, anchor_y - y0)
            # Ignore sub-pixel bounding-box jitter on stationary vehicles
            if delta_px < 1.2:
                inst_speed = 0.0
            else:
                dt_sec = df / self.fps
                inst_speed = (delta_px * self.meters_per_pixel / dt_sec) * 3.6
                inst_speed = min(self.max_speed_kmh, max(0.0, inst_speed))

            if tid in self._smoothed_speed:
                smoothed = (
                    self.ema_alpha * inst_speed
                    + (1.0 - self.ema_alpha) * self._smoothed_speed[tid]
                )
            else:
                smoothed = inst_speed

            self._smoothed_speed[tid] = smoothed
            speeds.append(round(smoothed, 1))

        return speeds


class FrameAnnotator:
    """
    Supervision-based frame annotator (Box + Label + Trajectory Trace + HUD banner)
    operating natively in BGR color space (fixes the legacy RGB<->BGR color inversion bug).
    """

    def __init__(self, fps: int = 25) -> None:
        self.box_annotator = sv.BoxAnnotator(thickness=2)
        self.label_annotator = sv.LabelAnnotator(
            text_thickness=1,
            text_scale=0.5,
            text_padding=5,
        )
        self.trace_annotator = None
        if hasattr(sv, "TraceAnnotator"):
            try:
                pos = getattr(sv.Position, "BOTTOM_CENTER", sv.Position.CENTER)
                self.trace_annotator = sv.TraceAnnotator(
                    thickness=2,
                    trace_length=max(15, int(fps)),
                    position=pos,
                )
            except Exception:
                self.trace_annotator = None

    def annotate(
        self,
        frame: np.ndarray,
        detections: sv.Detections,
        labels: list[str],
        hud_info: dict[str, Any] | None = None,
    ) -> np.ndarray:
        """Draw trajectory traces, bounding boxes, labels, and optional HUD overlay on BGR frame."""
        annotated = frame.copy()
        if detections is not None and len(detections) > 0:
            try:
                if (
                    self.trace_annotator is not None
                    and getattr(detections, "tracker_id", None) is not None
                ):
                    annotated = self.trace_annotator.annotate(
                        scene=annotated, detections=detections
                    )
                annotated = self.box_annotator.annotate(
                    scene=annotated, detections=detections
                )
                annotated = self.label_annotator.annotate(
                    scene=annotated, detections=annotated_detections(detections), labels=labels
                )
            except Exception:
                for xyxy, lab in zip(getattr(detections, "xyxy", []), labels):
                    x1, y1, x2, y2 = map(int, xyxy)
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 212, 170), 2)
                    cv2.putText(
                        annotated,
                        lab,
                        (x1, max(18, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (255, 255, 255),
                        2,
                    )

        if hud_info:
            annotated = self._draw_hud(annotated, hud_info)

        return annotated

    @staticmethod
    def _draw_hud(frame: np.ndarray, hud_info: dict[str, Any]) -> np.ndarray:
        """Render a clean semi-transparent telemetry overlay at the top-left of the video frame."""
        h, w = frame.shape[:2]
        overlay = frame.copy()
        box_w = min(w - 20, 460)
        box_h = 64
        cv2.rectangle(overlay, (12, 12), (12 + box_w, 12 + box_h), (12, 20, 28), -1)
        cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
        cv2.rectangle(frame, (12, 12), (12 + box_w, 12 + box_h), (0, 212, 170), 1)

        line1 = (
            f"{hud_info.get('model_name', 'YOLO')} | "
            f"Active: {hud_info.get('active', 0)} | "
            f"Unique Total: {hud_info.get('unique_total', 0)}"
        )
        line2 = (
            f"Avg Speed: {hud_info.get('avg_speed', 0.0):.1f} km/h | "
            f"FPS: {hud_info.get('infer_fps', 0.0):.1f}"
        )
        cv2.putText(
            frame,
            line1,
            (24, 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (126, 231, 214),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            line2,
            (24, 62),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (230, 247, 245),
            1,
            cv2.LINE_AA,
        )
        return frame


def annotated_detections(detections: sv.Detections) -> sv.Detections:
    return detections


def _resolve_ffmpeg_binary() -> str | None:
    """Locate ffmpeg executable on system PATH or via imageio_ffmpeg if installed."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        return ffmpeg_bin
    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _ensure_browser_compatible_mp4(raw_mp4_path: Path) -> Path:
    """
    Transcode OpenCV mp4v output into H.264 (yuv420p + faststart) when ffmpeg is available
    so HTML5 <video> players in Gradio and modern browsers play the video inline reliably.
    """
    ffmpeg_bin = _resolve_ffmpeg_binary()
    if not ffmpeg_bin or not raw_mp4_path.exists():
        return raw_mp4_path

    h264_path = raw_mp4_path.with_name(raw_mp4_path.stem + "_h264.mp4")
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(raw_mp4_path),
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-an",
        str(h264_path),
    ]
    try:
        subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
            timeout=180,
        )
        if h264_path.exists() and h264_path.stat().st_size > 0:
            try:
                raw_mp4_path.unlink(missing_ok=True)
            except Exception:
                pass
            return h264_path
    except Exception:
        pass

    return raw_mp4_path


def process_video(
    model_or_choice: YOLO | str,
    input_video: str | Path,
    output_path: str | Path | None = None,
    conf: float = 0.45,
    iou: float = 0.45,
    meters_per_pixel: float = 0.05,
    analysis_choice: str = "Per Detik",
    smoothing_window: int = 3,
    max_frames: int | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """
    End-to-end video detection, ByteTrack multi-object tracking, speed estimation (km/h),
    deduplicated vehicle counting, and smoothed KMeans traffic density analysis.
    """
    if isinstance(model_or_choice, str):
        model = load_model(model_or_choice)
        model_info = get_model_info(model_or_choice)
        model_label = model_or_choice
    else:
        model = model_or_choice
        model_info = {"default_imgsz": 640}
        model_label = "YOLO Custom"

    imgsz = int(model_info.get("default_imgsz", 640))

    cap = cv2.VideoCapture(str(input_video))
    if not cap.isOpened():
        raise ValueError(f"Tidak dapat membuka file video: {input_video}")

    raw_fps = cap.get(cv2.CAP_PROP_FPS)
    fps = float(raw_fps) if raw_fps and raw_fps > 0 else 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if max_frames is not None and max_frames > 0 and total_frames > 0:
        total_frames = min(total_frames, int(max_frames))

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    session_dir = Path(tempfile.mkdtemp(prefix="yolo_traffic_"))
    if output_path is None:
        raw_out_path = session_dir / "annotated_raw.mp4"
    else:
        raw_out_path = Path(output_path)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(raw_out_path), fourcc, fps, (width, height))

    tracker = ByteTrackEngine(frame_rate=int(round(fps)), conf_threshold=conf)
    speed_estimator = SpeedEstimator(fps=fps, meters_per_pixel=meters_per_pixel)
    annotator = FrameAnnotator(fps=int(round(fps)))

    names_map: dict[int, str] = getattr(model, "names", {i: c for i, c in enumerate(VEHICLE_CLASSES)})

    frame_records: list[dict[str, Any]] = []
    detection_records: list[dict[str, Any]] = []
    seen_track_ids: set[int] = set()

    frame_id = 0
    total_infer_ms = 0.0

    while True:
        if max_frames is not None and max_frames > 0 and frame_id >= max_frames:
            break

        ret, frame = cap.read()
        if not ret:
            break

        t0 = time.perf_counter()
        # Predict with slightly lower confidence floor so ByteTrack can associate low-score boxes
        infer_conf = max(0.15, conf * 0.8)
        results = model.predict(
            frame,
            conf=infer_conf,
            iou=iou,
            imgsz=imgsz,
            verbose=False,
        )
        yolo_res = results[0] if results else None
        tracked = (
            tracker.update(yolo_res, frame=frame, conf_filter=conf)
            if yolo_res is not None
            else sv.Detections.empty()
        )
        infer_ms = (time.perf_counter() - t0) * 1000.0
        total_infer_ms += infer_ms

        speeds = speed_estimator.update(frame_id, tracked)

        time_sec = frame_id / fps
        second = int(time_sec)
        minute = int(time_sec // 60)
        hour = int(time_sec // 3600)

        active_by_class = {cls_name: 0 for cls_name in VEHICLE_CLASSES}
        labels: list[str] = []

        if len(tracked) > 0:
            xyxy_arr = tracked.xyxy
            cls_arr = (
                tracked.class_id
                if getattr(tracked, "class_id", None) is not None
                else np.zeros(len(tracked), dtype=int)
            )
            conf_arr = (
                tracked.confidence
                if getattr(tracked, "confidence", None) is not None
                else np.ones(len(tracked), dtype=float)
            )
            tid_arr = (
                tracked.tracker_id
                if getattr(tracked, "tracker_id", None) is not None
                else [None] * len(tracked)
            )

            for box, cls_id, score, tid, spd in zip(
                xyxy_arr, cls_arr, conf_arr, tid_arr, speeds
            ):
                cls_int = int(cls_id)
                cls_name = names_map.get(cls_int, f"class_{cls_int}")
                active_by_class[cls_name] = active_by_class.get(cls_name, 0) + 1

                tid_int = int(tid) if tid is not None else None
                if tid_int is not None:
                    seen_track_ids.add(tid_int)
                    labels.append(f"#{tid_int} {cls_name} {score:.2f} | {spd:.1f} km/h")
                else:
                    labels.append(f"{cls_name} {score:.2f}")

                x1, y1, x2, y2 = map(float, box)
                detection_records.append(
                    {
                        "frame_id": frame_id,
                        "time_sec": round(time_sec, 3),
                        "second": second,
                        "minute": minute,
                        "hour": hour,
                        "tracker_id": tid_int,
                        "class_id": cls_int,
                        "class_name": cls_name,
                        "confidence": round(float(score), 4),
                        "speed_kmh": float(spd),
                        "x1": round(x1, 1),
                        "y1": round(y1, 1),
                        "x2": round(x2, 1),
                        "y2": round(y2, 1),
                    }
                )

        active_total = int(len(tracked))
        frame_avg_speed = float(np.mean(speeds)) if speeds else 0.0
        infer_fps = 1000.0 / infer_ms if infer_ms > 0 else 0.0

        frame_rec: dict[str, Any] = {
            "frame_id": frame_id,
            "time_sec": round(time_sec, 3),
            "second": second,
            "minute": minute,
            "hour": hour,
            "active_vehicles": active_total,
            "avg_speed_kmh": round(frame_avg_speed, 2),
            "inference_ms": round(infer_ms, 2),
        }
        for cls_name, cnt in active_by_class.items():
            frame_rec[f"type_{cls_name}"] = cnt
        frame_records.append(frame_rec)

        annotated_bgr = annotator.annotate(
            frame=frame,
            detections=tracked,
            labels=labels,
            hud_info={
                "model_name": model_label,
                "active": active_total,
                "unique_total": len(seen_track_ids),
                "avg_speed": frame_avg_speed,
                "infer_fps": infer_fps,
            },
        )
        writer.write(annotated_bgr)

        frame_id += 1
        if progress_callback is not None and total_frames > 0:
            progress_callback(frame_id, total_frames)

    cap.release()
    writer.release()

    final_video_path = _ensure_browser_compatible_mp4(raw_out_path)

    frame_df = pd.DataFrame(frame_records)
    detections_df = pd.DataFrame(detection_records)

    clustered_df, cluster_meta = aggregate_traffic_metrics(
        frame_df=frame_df,
        detections_df=detections_df,
        analysis_choice=analysis_choice,
        smoothing_window=smoothing_window,
    )
    class_summary_df = compute_unique_vehicle_summary(detections_df)
    vehicle_tracks_df = compute_vehicle_tracks_table(detections_df)

    # Save downloadable CSV files in the session directory
    interval_csv_path = session_dir / "traffic_interval_analysis.csv"
    tracks_csv_path = session_dir / "vehicle_tracks_speed_log.csv"
    clustered_df.to_csv(interval_csv_path, index=False)
    vehicle_tracks_df.to_csv(tracks_csv_path, index=False)

    avg_infer_ms = (total_infer_ms / frame_id) if frame_id > 0 else 0.0
    avg_infer_fps = (1000.0 / avg_infer_ms) if avg_infer_ms > 0 else 0.0
    overall_avg_speed = (
        float(vehicle_tracks_df["avg_speed_kmh"].mean())
        if not vehicle_tracks_df.empty
        else 0.0
    )
    overall_max_speed = (
        float(vehicle_tracks_df["max_speed_kmh"].max())
        if not vehicle_tracks_df.empty
        else 0.0
    )

    summary_kpis = {
        "total_unique_vehicles": int(len(seen_track_ids)),
        "avg_speed_kmh": round(overall_avg_speed, 1),
        "max_speed_kmh": round(overall_max_speed, 1),
        "dominant_condition": cluster_meta.get("dominant_condition", "LANCAR"),
        "clustering_method": cluster_meta.get("method", "KMeans (k=3)"),
        "centroids": cluster_meta.get("centroids", {}),
        "counts_by_condition": cluster_meta.get("counts_by_condition", {}),
        "frames_processed": int(frame_id),
        "video_fps": round(fps, 2),
        "duration_sec": round(frame_id / fps, 2) if fps > 0 else 0.0,
        "avg_inference_ms": round(avg_infer_ms, 2),
        "avg_inference_fps": round(avg_infer_fps, 1),
        "model_names": names_map,
    }

    return {
        "video_path": str(final_video_path),
        "interval_csv_path": str(interval_csv_path),
        "tracks_csv_path": str(tracks_csv_path),
        "frame_df": frame_df,
        "detections_df": detections_df,
        "clustered_df": clustered_df,
        "class_summary_df": class_summary_df,
        "vehicle_tracks_df": vehicle_tracks_df,
        "summary": summary_kpis,
        "cluster_meta": cluster_meta,
    }


def extract_sample_frame(source_path: str | Path, frame_ratio: float = 0.25) -> np.ndarray:
    """Extract a representative BGR frame from a video or image path (for Notebook Cell 53 comparison)."""
    path = Path(source_path)
    if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        img = cv2.imread(str(path))
        if img is None:
            raise ValueError(f"Gagal membaca file gambar: {source_path}")
        return img

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Gagal membuka file video: {source_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    target_idx = max(0, min(total_frames - 1, int(total_frames * frame_ratio)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
    ret, frame = cap.read()
    if not ret or frame is None:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ret, frame = cap.read()
    cap.release()

    if not ret or frame is None:
        raise ValueError(f"Tidak dapat membaca frame dari video: {source_path}")
    return frame


def compare_models_on_frame(
    frame_bgr: np.ndarray,
    conf: float = 0.50,
    iou: float = 0.45,
) -> dict[str, Any]:
    """
    Run YOLOv12n (GA-Optimized) and YOLOv8n (GA-Optimized) side-by-side on the same frame
    (synchronized with Notebook Cell 53) and return RGB images + live comparison table.
    """
    outputs: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []

    for label in ["YOLOv12n (GA-Optimized)", "YOLOv8n (GA-Optimized)"]:
        model = load_model(label)
        info = get_model_info(label)
        imgsz = int(info.get("default_imgsz", 640))
        annotator = FrameAnnotator(fps=25)

        t0 = time.perf_counter()
        res = model.predict(frame_bgr, conf=conf, iou=iou, imgsz=imgsz, verbose=False)[0]
        tracked = sv.Detections.from_ultralytics(res)
        if len(tracked) > 0:
            tracked.tracker_id = np.arange(1, len(tracked) + 1, dtype=int)
        infer_ms = (time.perf_counter() - t0) * 1000.0

        names_map = getattr(model, "names", {i: c for i, c in enumerate(VEHICLE_CLASSES)})
        cls_ids = (
            tracked.class_id
            if getattr(tracked, "class_id", None) is not None
            else np.array([], dtype=int)
        )
        confs = (
            tracked.confidence
            if getattr(tracked, "confidence", None) is not None
            else np.array([], dtype=float)
        )
        tids = (
            tracked.tracker_id
            if getattr(tracked, "tracker_id", None) is not None
            else [None] * len(cls_ids)
        )

        labels = [
            f"#{int(t)} {names_map.get(int(c), str(c))} {float(s):.2f}"
            if t is not None
            else f"{names_map.get(int(c), str(c))} {float(s):.2f}"
            for t, c, s in zip(tids, cls_ids, confs)
        ]

        annotated_bgr = annotator.annotate(frame_bgr, tracked, labels)
        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

        class_counts = {c: 0 for c in VEHICLE_CLASSES}
        for c in cls_ids:
            cname = names_map.get(int(c), f"class_{int(c)}")
            class_counts[cname] = class_counts.get(cname, 0) + 1

        mean_conf = float(np.mean(confs)) if len(confs) > 0 else 0.0
        outputs[label] = annotated_rgb
        rows.append(
            {
                "Model": label,
                "Input Size": f"{imgsz}x{imgsz}",
                "Total Deteksi": int(len(tracked)),
                "Mean Confidence": round(mean_conf, 3),
                "Inference Time (ms)": round(infer_ms, 2),
                "FPS Est.": round(1000.0 / infer_ms, 1) if infer_ms > 0 else 0.0,
                "Car": class_counts.get("car", 0),
                "Motorcycle": class_counts.get("motorcycle", 0),
                "Bus": class_counts.get("bus", 0),
                "Truck": class_counts.get("truck", 0),
            }
        )

    return {
        "yolov12_rgb": outputs["YOLOv12n (GA-Optimized)"],
        "yolov8_rgb": outputs["YOLOv8n (GA-Optimized)"],
        "comparison_df": pd.DataFrame(rows),
    }
