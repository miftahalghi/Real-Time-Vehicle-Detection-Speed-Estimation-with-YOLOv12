from __future__ import annotations

import html
import tempfile
from pathlib import Path
from typing import Any

import cv2
import gradio as gr
import pandas as pd

try:
    from yolo_app.augmentation import get_offline_augmentation_table
    from yolo_app.charts import (
        build_autoencoder_loss_chart,
        build_benchmark_metrics_chart,
        build_checkpoint_curves_chart,
        build_class_distribution_chart,
        build_density_timeline_chart,
        build_per_class_map_chart,
        build_speed_profile_chart,
        render_takeaway_strip_html,
    )
    from yolo_app.detect_video import (
        compare_models_on_frame,
        process_video,
    )
    from yolo_app.model_loader import (
        MODEL_REGISTRY,
        PROJECT_ROOT,
    )
    from yolo_app.utils import INTERVAL_OPTIONS, aggregate_traffic_metrics
except ImportError:
    from augmentation import get_offline_augmentation_table
    from charts import (
        build_autoencoder_loss_chart,
        build_benchmark_metrics_chart,
        build_checkpoint_curves_chart,
        build_class_distribution_chart,
        build_density_timeline_chart,
        build_per_class_map_chart,
        build_speed_profile_chart,
        render_takeaway_strip_html,
    )
    from detect_video import (
        compare_models_on_frame,
        process_video,
    )
    from model_loader import (
        MODEL_REGISTRY,
        PROJECT_ROOT,
    )
    from utils import INTERVAL_OPTIONS, aggregate_traffic_metrics


# Team-calibrated standard thresholds for zero-config single-frame comparison
DEFAULT_COMPARE_CONF = 0.45
DEFAULT_COMPARE_IOU = 0.45

MODEL_DROPDOWN_CHOICES: list[tuple[str, str]] = [
    (
        "YOLOv12n · Rekomendasi Utama (Presisi 90.9%, Hemat Komputasi)",
        "YOLOv12n (GA-Optimized)",
    ),
    (
        "YOLOv8n · Alternatif Jarak Jauh (Recall 80.5%, Unggul Motor & Truk)",
        "YOLOv8n (GA-Optimized)",
    ),
]


CUSTOM_CSS = """
/* Base Layer & Accessibility Affordances (R-32, R-39) */
.gradio-container {
    max-width: 1360px !important;
    margin: 0 auto !important;
    padding: 18px 22px 36px 22px !important;
    font-family: "IBM Plex Sans", Inter, system-ui, -apple-system, sans-serif !important;
    color: #f2f1ed !important;
    overflow-x: clip;
}

.gradio-container a[href],
.gradio-container button:not(:disabled),
.gradio-container summary,
.gradio-container select:not(:disabled),
.gradio-container label,
.gradio-container [role="tab"],
.gradio-container [role="button"],
.gradio-container input[type="radio"]:not(:disabled),
.gradio-container input[type="checkbox"]:not(:disabled) {
    cursor: pointer !important;
}

.gradio-container button:disabled,
.gradio-container input:disabled,
.gradio-container select:disabled,
.gradio-container [aria-disabled="true"] {
    cursor: not-allowed !important;
    opacity: 0.6;
}

.gradio-container a:focus-visible,
.gradio-container button:focus-visible,
.gradio-container input:focus-visible,
.gradio-container select:focus-visible,
.gradio-container textarea:focus-visible,
.gradio-container summary:focus-visible,
.gradio-container [role="tab"]:focus-visible {
    outline: 2px solid #4796f5 !important;
    outline-offset: 2px !important;
}

/* Minimum 44px touch targets for interactive buttons and tabs (R-03) */
.gradio-container button,
.gradio-container [role="tab"] {
    min-height: 44px !important;
    border-radius: 4px !important;
    font-weight: 600 !important;
}

@media (prefers-reduced-motion: reduce) {
    .gradio-container *,
    .gradio-container *::before,
    .gradio-container *::after {
        animation-duration: 0.01ms !important;
        animation-iteration-count: 1 !important;
        transition-duration: 0.01ms !important;
        scroll-behavior: auto !important;
    }
}

/* Top Masthead (Flat Editorial Instrument Header, Zero Pill Badges) */
.masthead {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-end;
    gap: 16px;
    padding: 4px 0 16px 0;
    margin-bottom: 14px;
    border-bottom: 1px solid #2a323f;
}
.masthead-title {
    font-size: clamp(1.25rem, 2vw, 1.55rem);
    font-weight: 700;
    color: #f2f1ed;
    margin: 0 0 4px 0;
    letter-spacing: -0.015em;
    line-height: 1.2;
}
.masthead-sub {
    font-size: 0.85rem;
    color: #b8b6ae;
    margin: 0;
}
.masthead-readout {
    display: flex;
    align-items: center;
    gap: 14px;
    background: #161b22;
    border: 1px solid #2a323f;
    border-radius: 6px;
    padding: 8px 14px;
}
.readout-item {
    display: flex;
    flex-direction: column;
    gap: 2px;
}
.readout-label {
    font-size: 0.72rem;
    color: #94928b;
    font-weight: 600;
}
.readout-val {
    font-family: "IBM Plex Mono", ui-monospace, SFMono-Regular, Consolas, monospace;
    font-size: 0.82rem;
    font-weight: 600;
    color: #f2f1ed;
    font-variant-numeric: tabular-nums;
}

/* Asymmetric Headline Takeaway Strip */
.takeaway-strip {
    background: #161b22;
    border: 1px solid #2a323f;
    border-radius: 6px;
    padding: 16px 20px;
    display: grid;
    grid-template-columns: minmax(0, 1.5fr) minmax(0, 1fr);
    gap: 20px;
    align-items: center;
    margin-bottom: 12px;
}
.takeaway-error {
    grid-template-columns: 1fr;
    border-color: #d95926;
}
.takeaway-kicker {
    margin-bottom: 6px;
}
.state-chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-family: "IBM Plex Mono", ui-monospace, monospace;
    font-size: 0.75rem;
    font-weight: 600;
    color: #f2f1ed;
    background: #1d2430;
    border: 1px solid #626e82;
    border-radius: 4px;
    padding: 3px 8px;
}
.state-chip-lancar {
    border-color: #199e70;
}
.state-chip-ramai {
    border-color: #3987e5;
}
.state-chip-padat {
    border-color: #d95926;
}
.takeaway-headline {
    font-size: clamp(1.05rem, 1.6vw, 1.28rem);
    font-weight: 700;
    color: #f2f1ed;
    margin: 0 0 4px 0;
    line-height: 1.3;
}
.takeaway-sub {
    font-size: 0.84rem;
    color: #b8b6ae;
    margin: 0;
    line-height: 1.45;
}
.takeaway-metrics {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 12px;
    border-left: 1px solid #2a323f;
    padding-left: 18px;
}
.metric-cell {
    display: flex;
    flex-direction: column;
    gap: 3px;
    min-width: 0;
}
.metric-label {
    font-size: 0.74rem;
    color: #94928b;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.metric-num {
    font-family: "IBM Plex Mono", ui-monospace, monospace;
    font-size: clamp(1.15rem, 1.8vw, 1.45rem);
    font-weight: 700;
    color: #f2f1ed;
    line-height: 1.15;
}
.metric-num small {
    font-size: 0.75rem;
    font-weight: 500;
    color: #94928b;
}

/* Tab 2: Team Decision Verdict Banner (Asymmetric Primary + Alternative) */
.verdict-grid {
    display: grid;
    grid-template-columns: minmax(0, 1.25fr) minmax(0, 1fr);
    gap: 16px;
    margin-bottom: 14px;
}
.verdict-primary {
    background: #161b22;
    border: 1px solid #3987e5;
    border-radius: 6px;
    padding: 18px 20px;
}
.verdict-alt {
    background: #161b22;
    border: 1px solid #2a323f;
    border-radius: 6px;
    padding: 18px 20px;
}
.verdict-kicker {
    font-family: "IBM Plex Mono", ui-monospace, monospace;
    font-size: 0.74rem;
    color: #94928b;
    display: block;
    margin-bottom: 5px;
}
.verdict-title {
    font-size: clamp(1.02rem, 1.4vw, 1.16rem);
    font-weight: 700;
    color: #f2f1ed;
    margin: 0 0 10px 0;
    line-height: 1.3;
}
.verdict-list {
    margin: 0;
    padding-left: 18px;
    color: #b8b6ae;
    font-size: 0.85rem;
    line-height: 1.55;
}
.verdict-list li {
    margin-bottom: 4px;
}
.verdict-list strong {
    color: #f2f1ed;
}

/* Section Divider Header */
.section-head {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: baseline;
    gap: 8px;
    padding: 16px 0 8px 0;
    border-top: 1px solid #2a323f;
    margin-top: 12px;
}
.section-head h3 {
    font-size: 1.02rem;
    font-weight: 700;
    color: #f2f1ed;
    margin: 0;
}
.section-head span {
    font-size: 0.82rem;
    color: #94928b;
}

/* Compact Inline Status Strip for Single-Photo Proof */
.proof-note {
    background: #11151b;
    border: 1px solid #2a323f;
    border-radius: 6px;
    padding: 12px 14px;
    font-size: 0.84rem;
    color: #b8b6ae;
    line-height: 1.45;
}
.proof-note strong {
    color: #f2f1ed;
}

/* Tab 3: Quantitative Experiment Impact Matrix */
.impact-matrix {
    background: #161b22;
    border: 1px solid #2a323f;
    border-radius: 6px;
    overflow: hidden;
    margin-bottom: 16px;
}
.impact-row {
    display: grid;
    grid-template-columns: 200px 260px minmax(0, 1fr);
    gap: 16px;
    padding: 13px 18px;
    border-bottom: 1px solid #222934;
    align-items: baseline;
}
.impact-row:last-child {
    border-bottom: none;
}
.impact-header {
    background: #11151b;
    font-size: 0.76rem;
    font-weight: 600;
    color: #94928b;
    padding: 10px 18px;
}
.impact-stage {
    font-weight: 700;
    color: #f2f1ed;
    font-size: 0.86rem;
}
.impact-method {
    font-family: "IBM Plex Mono", ui-monospace, monospace;
    font-size: 0.8rem;
    color: #b8b6ae;
}
.impact-finding {
    font-size: 0.86rem;
    color: #f2f1ed;
}
.impact-finding span {
    color: #b8b6ae;
}

/* Three-State Responsive Breakpoints: Tablet (<= 1040px) & Phone (<= 680px) (R-03) */
@media (max-width: 1040px) {
    .takeaway-strip,
    .verdict-grid {
        grid-template-columns: 1fr;
        gap: 14px;
    }
    .takeaway-metrics {
        border-left: none;
        border-top: 1px solid #2a323f;
        padding-left: 0;
        padding-top: 12px;
    }
    .impact-row {
        grid-template-columns: 170px minmax(0, 1fr);
        gap: 10px;
    }
    .impact-header {
        display: none;
    }
    .impact-finding {
        grid-column: 1 / -1;
    }
}

@media (max-width: 680px) {
    .gradio-container {
        padding: 10px 12px 24px 12px !important;
    }
    .masthead {
        flex-direction: column;
        align-items: flex-start;
        gap: 10px;
    }
    .masthead-readout {
        width: 100%;
    }
    .takeaway-metrics {
        grid-template-columns: 1fr;
        gap: 8px;
    }
    .metric-cell {
        flex-direction: row;
        justify-content: space-between;
        align-items: baseline;
    }
    .impact-row {
        grid-template-columns: 1fr;
        gap: 4px;
        padding: 12px 14px;
    }
}
"""


def build_theme() -> gr.themes.Base:
    """
    Build a high-contrast dark instrument theme for Gradio 6.
    Both standard and *_dark tokens are locked to verified WCAG AA pairings:
    - Primary ink #f2f1ed on #161b22 (15.31:1)
    - Secondary ink #b8b6ae on #161b22 (8.52:1)
    - Subdued ink #94928b on #161b22 (5.55:1)
    - Input/control border #626e82 on #161b22 (3.35:1 non-text contrast)
    - Primary button #ffffff on #1f6feb (4.63:1)
    """
    theme = gr.themes.Base(
        primary_hue=gr.themes.colors.blue,
        neutral_hue=gr.themes.colors.slate,
        font=[gr.themes.GoogleFont("IBM Plex Sans"), "Inter", "system-ui", "sans-serif"],
        font_mono=[gr.themes.GoogleFont("IBM Plex Mono"), "ui-monospace", "monospace"],
    )
    return theme.set(
        body_background_fill="#0f1216",
        body_background_fill_dark="#0f1216",
        body_text_color="#f2f1ed",
        body_text_color_dark="#f2f1ed",
        body_text_color_subdued="#94928b",
        body_text_color_subdued_dark="#94928b",
        background_fill_primary="#161b22",
        background_fill_primary_dark="#161b22",
        background_fill_secondary="#11151b",
        background_fill_secondary_dark="#11151b",
        block_background_fill="#161b22",
        block_background_fill_dark="#161b22",
        block_border_color="#2a323f",
        block_border_color_dark="#2a323f",
        block_label_background_fill="#1d2430",
        block_label_background_fill_dark="#1d2430",
        block_label_text_color="#f2f1ed",
        block_label_text_color_dark="#f2f1ed",
        block_title_text_color="#f2f1ed",
        block_title_text_color_dark="#f2f1ed",
        border_color_primary="#3b4659",
        border_color_primary_dark="#3b4659",
        input_background_fill="#11151b",
        input_background_fill_dark="#11151b",
        input_border_color="#626e82",
        input_border_color_dark="#626e82",
        button_primary_background_fill="#1f6feb",
        button_primary_background_fill_dark="#1f6feb",
        button_primary_background_fill_hover="#1a5fd0",
        button_primary_background_fill_hover_dark="#1a5fd0",
        button_primary_text_color="#ffffff",
        button_primary_text_color_dark="#ffffff",
        button_secondary_background_fill="#1d2430",
        button_secondary_background_fill_dark="#1d2430",
        button_secondary_border_color="#626e82",
        button_secondary_border_color_dark="#626e82",
        button_secondary_text_color="#f2f1ed",
        button_secondary_text_color_dark="#f2f1ed",
        table_even_background_fill="#161b22",
        table_even_background_fill_dark="#161b22",
        table_odd_background_fill="#11151b",
        table_odd_background_fill_dark="#11151b",
        table_border_color="#2a323f",
        table_border_color_dark="#2a323f",
    )


def _write_csv_temp(df: pd.DataFrame, prefix: str) -> str:
    tmp = tempfile.NamedTemporaryFile(delete=False, prefix=f"{prefix}_", suffix=".csv")
    tmp_path = tmp.name
    tmp.close()
    df.to_csv(tmp_path, index=False, encoding="utf-8")
    return tmp_path


def _discover_sample_videos() -> list[str]:
    """Discover optional sample .mp4/.avi/.mov files inside repo assets/ directory."""
    candidates: list[str] = []
    for folder in [PROJECT_ROOT / "assets", PROJECT_ROOT / "yolo_app" / "assets"]:
        if folder.exists() and folder.is_dir():
            for ext in ("*.mp4", "*.avi", "*.mov"):
                for p in sorted(folder.glob(ext)):
                    candidates.append(str(p))
    return candidates


def build_architecture_table_df() -> pd.DataFrame:
    """Side-by-side architecture + GA + validation benchmark table (zero em dashes)."""
    v12 = MODEL_REGISTRY["YOLOv12n (GA-Optimized)"]
    v8 = MODEL_REGISTRY["YOLOv8n (GA-Optimized)"]
    rows = [
        ("File Checkpoint", v12["weights_filename"], v8["weights_filename"]),
        ("Tipe Arsitektur", v12["architecture"], v8["architecture"]),
        ("Jumlah Layer", str(v12["layers"]), str(v8["layers"])),
        ("Jumlah Parameter", f"{v12['parameters']:,} ({v12['params_m']}M)", f"{v8['parameters']:,} ({v8['params_m']}M)"),
        ("Beban Komputasi", f"{v12['gflops']} GFLOPs", f"{v8['gflops']} GFLOPs"),
        ("GA Learning Rate (lr0)", str(v12["ga_hyperparameters"]["lr0"]), str(v8["ga_hyperparameters"]["lr0"])),
        ("GA Batch Size", str(v12["ga_hyperparameters"]["batch"]), str(v8["ga_hyperparameters"]["batch"])),
        ("GA Resolusi Input", f"{v12['ga_hyperparameters']['imgsz']} px", f"{v8['ga_hyperparameters']['imgsz']} px"),
        ("Validation mAP50", f"{v12['validation_metrics']['mAP50']*100:.2f}% (0.8437)", f"{v8['validation_metrics']['mAP50']*100:.2f}% (0.8698)"),
        ("Validation mAP50-95", f"{v12['validation_metrics']['mAP50-95']*100:.2f}% (0.6967)", f"{v8['validation_metrics']['mAP50-95']*100:.2f}% (0.6961)"),
        ("Validation Precision", f"{v12['validation_metrics']['Precision']*100:.2f}% (0.9087)", f"{v8['validation_metrics']['Precision']*100:.2f}% (0.8183)"),
        ("Validation Recall", f"{v12['validation_metrics']['Recall']*100:.2f}% (0.7196)", f"{v8['validation_metrics']['Recall']*100:.2f}% (0.8050)"),
        ("mAP50: Bus", f"{v12['per_class_map50']['bus']*100:.1f}%", f"{v8['per_class_map50']['bus']*100:.1f}%"),
        ("mAP50: Mobil", f"{v12['per_class_map50']['car']*100:.1f}%", f"{v8['per_class_map50']['car']*100:.1f}%"),
        ("mAP50: Motor", f"{v12['per_class_map50']['motorcycle']*100:.1f}%", f"{v8['per_class_map50']['motorcycle']*100:.1f}%"),
        ("mAP50: Truk", f"{v12['per_class_map50']['truck']*100:.1f}%", f"{v8['per_class_map50']['truck']*100:.1f}%"),
    ]
    return pd.DataFrame(rows, columns=["Parameter Evaluasi", "YOLOv12n (GA-Optimized)", "YOLOv8n (GA-Optimized)"])


def run_video_analysis(
    video_path: str | None,
    model_choice: str,
    conf_threshold: float,
    iou_threshold: float,
    analysis_choice: str,
    meters_per_pixel: float,
    smoothing_window: int,
    max_frames_limit: int,
    progress: gr.Progress = gr.Progress(),
) -> tuple[Any, ...]:
    """Execute full YOLO + ByteTrack + Speed Estimation + KMeans pipeline on uploaded video."""
    if not video_path:
        raise gr.Error(
            "Belum ada file video dipilih. Unggah file .mp4, .avi, atau .mov pada kolom kiri terlebih dahulu."
        )

    max_frames = int(max_frames_limit) if int(max_frames_limit) > 0 else None

    def _on_progress(done_frames: int, total_frames: int) -> None:
        if total_frames > 0:
            progress(
                done_frames / total_frames,
                desc=f"Memproses frame {done_frames:,}/{total_frames:,} ({model_choice})",
            )

    result = process_video(
        model_or_choice=model_choice,
        input_video=video_path,
        conf=float(conf_threshold),
        iou=float(iou_threshold),
        meters_per_pixel=float(meters_per_pixel),
        analysis_choice=analysis_choice,
        smoothing_window=int(smoothing_window),
        max_frames=max_frames,
        progress_callback=_on_progress,
    )

    summary = result["summary"]
    clustered_df = result["clustered_df"]
    cluster_meta = result["cluster_meta"]
    class_summary_df = result["class_summary_df"]
    vehicle_tracks_df = result["vehicle_tracks_df"]
    output_video_path = result["video_path"]
    timeseries_csv = result["interval_csv_path"]
    tracks_csv = result["tracks_csv_path"]

    takeaway_html = render_takeaway_strip_html(
        summary=summary,
        clustered_df=clustered_df,
        class_summary_df=class_summary_df,
    )

    density_fig = build_density_timeline_chart(
        clustered_df,
        cluster_meta=cluster_meta,
        analysis_choice=analysis_choice,
    )
    cls_fig = build_class_distribution_chart(class_summary_df)
    spd_fig = build_speed_profile_chart(vehicle_tracks_df)

    cached_state = {
        "frame_df": result["frame_df"],
        "detections_df": result["detections_df"],
        "class_summary_df": class_summary_df,
        "summary": summary,
        "model_choice": model_choice,
    }

    return (
        takeaway_html,
        output_video_path,
        density_fig,
        cls_fig,
        spd_fig,
        gr.update(visible=True),
        output_video_path,
        timeseries_csv,
        tracks_csv,
        vehicle_tracks_df,
        clustered_df,
        cached_state,
    )


def reaggregate_cached_session(
    cached_state: dict[str, Any] | None,
    analysis_choice: str,
    smoothing_window: int,
) -> tuple[Any, ...]:
    """
    Instantly recompute interval aggregation & KMeans clustering when user adjusts
    'Interval Agregasi Waktu' or 'Smoothing Window' without re-running video inference.
    """
    if not cached_state or "frame_df" not in cached_state:
        return (
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
        )

    clustered_df, cluster_meta = aggregate_traffic_metrics(
        cached_state["frame_df"],
        cached_state["detections_df"],
        analysis_choice=analysis_choice,
        smoothing_window=int(smoothing_window),
    )

    updated_summary = dict(cached_state["summary"])
    updated_summary["dominant_condition"] = cluster_meta["dominant_condition"]
    updated_summary["clustering_method"] = cluster_meta["method"]
    updated_summary["centroids"] = cluster_meta["centroids"]
    cached_state["summary"] = updated_summary

    takeaway_html = render_takeaway_strip_html(
        summary=updated_summary,
        clustered_df=clustered_df,
        class_summary_df=cached_state.get("class_summary_df"),
    )
    density_fig = build_density_timeline_chart(
        clustered_df,
        cluster_meta=cluster_meta,
        analysis_choice=analysis_choice,
    )
    timeseries_csv = _write_csv_temp(clustered_df, "traffic_timeseries_kmeans")

    return (
        takeaway_html,
        density_fig,
        clustered_df,
        timeseries_csv,
        cached_state,
    )


def run_side_by_side_comparison(
    image_path: str | None,
) -> tuple[Any, Any, Any, pd.DataFrame, str]:
    """
    Compare YOLOv12n (GA) vs YOLOv8n (GA) on a single uploaded road photo using the
    team's standard calibrated thresholds (conf=0.45, iou=0.45) with zero extra sliders.
    """
    if not image_path:
        raise gr.Error(
            "Unggah 1 foto jalan raya (.jpg atau .png) terlebih dahulu sebelum membandingkan."
        )

    frame_bgr = cv2.imread(str(image_path))
    if frame_bgr is None:
        raise gr.Error("Gagal membaca file gambar. Gunakan format JPG, PNG, atau WEBP.")

    comp = compare_models_on_frame(
        frame_bgr,
        conf=DEFAULT_COMPARE_CONF,
        iou=DEFAULT_COMPARE_IOU,
    )

    comp_df = comp["comparison_df"]
    r12 = comp_df.iloc[0]
    r8 = comp_df.iloc[1]

    n12, n8 = int(r12["Total Deteksi"]), int(r8["Total Deteksi"])
    ms12, ms8 = float(r12["Inference Time (ms)"]), float(r8["Inference Time (ms)"])

    if n8 > n12:
        diff_finding = f"YOLOv8n menangkap {n8 - n12} kendaraan lebih banyak ({n8} vs {n12})"
    elif n12 > n8:
        diff_finding = f"YOLOv12n menangkap {n12 - n8} kendaraan lebih banyak ({n12} vs {n8})"
    else:
        diff_finding = f"Kedua model mendeteksi jumlah yang sama ({n12} kendaraan)"

    faster_model = "YOLOv12n" if ms12 <= ms8 else "YOLOv8n"
    speed_diff = abs(ms12 - ms8)
    fname = Path(image_path).name

    note_html = f"""
    <div class="proof-note" role="status" aria-live="polite">
        <strong>Hasil uji ({html.escape(fname)}):</strong>
        {html.escape(diff_finding)} · {faster_model} lebih cepat {speed_diff:.1f} ms
        (kalibrasi standar: Confidence {DEFAULT_COMPARE_CONF:.2f}, IoU {DEFAULT_COMPARE_IOU:.2f}).
    </div>
    """

    return (
        gr.update(visible=True),
        comp["yolov12_rgb"],
        comp["yolov8_rgb"],
        comp_df,
        note_html,
    )


def create_app() -> gr.Blocks:
    """Construct the streamlined, decision-oriented Gradio 6 application."""
    default_model = "YOLOv12n (GA-Optimized)"
    sample_videos = _discover_sample_videos()

    with gr.Blocks(title="Deteksi & Estimasi Kecepatan Kendaraan") as demo:
        session_cache = gr.State(value=None)

        # Flat Editorial Masthead (Single Team Decision Readout, Zero Pill Badges)
        gr.HTML(
            """
            <header class="masthead">
                <div>
                    <h1 class="masthead-title">Deteksi &amp; Estimasi Kecepatan Kendaraan</h1>
                    <p class="masthead-sub">Solusi Pemantauan Lalu Lintas · YOLOv12n + ByteTrack + KMeans</p>
                </div>
                <div class="masthead-readout" aria-label="Rekomendasi model utama">
                    <div class="readout-item">
                        <span class="readout-label">Model Produksi Utama</span>
                        <span class="readout-val">YOLOv12n (480px) · 90.9% Presisi · 6.3 GFLOPs</span>
                    </div>
                </div>
            </header>
            """
        )

        with gr.Tabs():
            # =========================================================================
            # TAB 1: VIDEO INSPECTION WORKSPACE (SPACIOUS, 3 CHARTS + COLLAPSED AUDIT)
            # =========================================================================
            with gr.Tab("Inspeksi Video"):
                with gr.Row():
                    # Left Control Rail (Streamlined, Video + Primary CTA Above the Fold)
                    with gr.Column(scale=4, min_width=310):
                        model_dropdown = gr.Dropdown(
                            choices=MODEL_DROPDOWN_CHOICES,
                            value=default_model,
                            label="Model Deteksi",
                        )

                        video_input = gr.Video(
                            label="Rekaman Video Jalan Raya (.mp4, .avi, .mov)",
                            sources=["upload"],
                        )

                        if sample_videos:
                            gr.Examples(
                                examples=[[v] for v in sample_videos],
                                inputs=[video_input],
                                label="Contoh Rekaman Tersedia",
                            )

                        run_btn = gr.Button(
                            "Proses Video",
                            variant="primary",
                            size="lg",
                        )

                        interval_dropdown = gr.Dropdown(
                            choices=list(INTERVAL_OPTIONS.keys()),
                            value="Per Detik",
                            label="Interval Agregasi Waktu (Pembaruan Instan)",
                        )

                        with gr.Accordion("Pengaturan Kalibrasi Lanjutan", open=False):
                            conf_slider = gr.Slider(
                                minimum=0.15,
                                maximum=0.90,
                                value=0.45,
                                step=0.05,
                                label="Ambang Keyakinan (Confidence)",
                            )
                            iou_slider = gr.Slider(
                                minimum=0.20,
                                maximum=0.85,
                                value=0.45,
                                step=0.05,
                                label="Ambang Tumpang Tindih (NMS IoU)",
                            )
                            mpp_slider = gr.Slider(
                                minimum=0.01,
                                maximum=0.25,
                                value=0.05,
                                step=0.005,
                                label="Skala Jarak (Meter per Piksel)",
                            )
                            smooth_slider = gr.Slider(
                                minimum=1,
                                maximum=10,
                                value=3,
                                step=1,
                                label="Rentang Penghalusan (Moving Average)",
                            )
                            max_frames_number = gr.Number(
                                value=0,
                                minimum=0,
                                maximum=5000,
                                precision=0,
                                label="Batas Frame Uji Cepat (0 = Semua Frame)",
                            )

                    # Right Focal Workspace: Takeaway -> Annotated Video -> 1+2 Charts -> Progressive Data
                    with gr.Column(scale=8, min_width=560):
                        takeaway_strip = gr.HTML(value=render_takeaway_strip_html(None))

                        video_output = gr.Video(
                            label="Video Hasil Pelacakan ID ByteTrack & Kecepatan (km/h)",
                            interactive=False,
                        )

                        plot_density = gr.Plot(
                            value=build_density_timeline_chart(None, None, "Per Detik"),
                            label="Tren Kepadatan & Klaster KMeans",
                        )

                        with gr.Row():
                            plot_classes = gr.Plot(
                                value=build_class_distribution_chart(None),
                                label="Komposisi Kelas Kendaraan",
                            )
                            plot_speeds = gr.Plot(
                                value=build_speed_profile_chart(None),
                                label="Profil Kecepatan (km/h)",
                            )

                        # Revealed automatically only after video processing succeeds (zero empty file boxes)
                        with gr.Group(visible=False) as export_group:
                            with gr.Row():
                                dl_video = gr.File(label="Unduh Video Teranotasi (.mp4)")
                                dl_ts_csv = gr.File(label="Unduh CSV Kepadatan Interval (.csv)")
                                dl_tracks_csv = gr.File(label="Unduh CSV Log Kendaraan (.csv)")

                        # Secondary audit tables tucked into a single collapsed accordion
                        with gr.Accordion("Lihat Rincian Data Tabel (Per ID & Per Interval)", open=False):
                            with gr.Tabs():
                                with gr.Tab("Log per ID Kendaraan"):
                                    df_tracks_out = gr.Dataframe(
                                        label="Daftar Kendaraan Unik Terlacak (ByteTrack ID)",
                                        interactive=False,
                                    )
                                with gr.Tab("Data per Interval (KMeans)"):
                                    df_clustered_out = gr.Dataframe(
                                        label="Tabel Kepadatan & Klaster per Interval Waktu",
                                        interactive=False,
                                        wrap=True,
                                    )

            # =========================================================================
            # TAB 2: MODEL COMPARISON (TEAM VERDICT + EVIDENCE + ZERO-CONFIG 1-PHOTO PROOF)
            # =========================================================================
            with gr.Tab("Komparasi Model"):
                gr.HTML(
                    """
                    <section class="verdict-grid" aria-label="Keputusan rekomendasi model tim">
                        <div class="verdict-primary">
                            <span class="verdict-kicker">REKOMENDASI UTAMA TIM · YOLOV12N (BEST_V12.PT · 480PX)</span>
                            <h2 class="verdict-title">Dipilih sebagai default produksi: Presisi 90.9% dan 22% lebih ringan</h2>
                            <ul class="verdict-list">
                                <li><strong>Minim salah hitung (+9.0 poin Presisi):</strong> 90.87% vs 81.83% pada YOLOv8n untuk mencegah penghitungan palsu pada latar jalan padat</li>
                                <li><strong>Efisien di CPU/edge:</strong> 6.3 GFLOPs vs 8.1 GFLOPs dan 2.56M vs 3.01M parameter</li>
                            </ul>
                        </div>
                        <div class="verdict-alt">
                            <span class="verdict-kicker">ALTERNATIF KHUSUS · YOLOV8N (BEST_V8.PT · 640PX)</span>
                            <h2 class="verdict-title">Gunakan pada kamera tinggi/jarak jauh: Recall 80.5%</h2>
                            <ul class="verdict-list">
                                <li><strong>Menangkap objek lebih kecil (+8.5 poin Recall):</strong> 80.50% vs 71.96% dan mAP50 total 86.98%</li>
                                <li><strong>Deteksi truk +9.5 poin lebih akurat:</strong> mAP50 kelas truk 60.6% vs 51.1%</li>
                            </ul>
                        </div>
                    </section>
                    """
                )

                with gr.Row():
                    gr.Plot(value=build_benchmark_metrics_chart(), label="Presisi vs Recall Validasi")
                    gr.Plot(value=build_per_class_map_chart(), label="Akurasi mAP50 per Jenis Kendaraan")

                # Streamlined Zero-Config Single-Photo Proof (1 Upload + 1 Button; Results Expand on Run)
                gr.HTML(
                    """
                    <div class="section-head">
                        <h3>Uji Bukti Langsung pada 1 Foto</h3>
                        <span>Tanpa pengaturan tambahan · memakai kalibrasi standar tim (Confidence 0.45, NMS IoU 0.45)</span>
                    </div>
                    """
                )

                with gr.Row(equal_height=True):
                    with gr.Column(scale=3):
                        comp_img_in = gr.Image(
                            type="filepath",
                            label="Unggah 1 Foto Jalan Raya (.jpg / .png)",
                            height=220,
                        )
                    with gr.Column(scale=2):
                        comp_btn = gr.Button(
                            "Bandingkan YOLOv12n vs YOLOv8n",
                            variant="primary",
                            size="lg",
                        )
                        comp_note_html = gr.HTML(
                            value="""
                            <div class="proof-note" role="status" aria-live="polite">
                                <strong>Siap menguji:</strong> unggah 1 foto jalan raya untuk memverifikasi perbedaan deteksi dan kecepatan inferensi kedua model secara langsung.
                            </div>
                            """
                        )

                with gr.Group(visible=False) as comp_results_group:
                    with gr.Row():
                        comp_out_v12 = gr.Image(
                            type="numpy",
                            label="Deteksi YOLOv12n (480px · Rekomendasi Utama)",
                            interactive=False,
                        )
                        comp_out_v8 = gr.Image(
                            type="numpy",
                            label="Deteksi YOLOv8n (640px · Alternatif Jarak Jauh)",
                            interactive=False,
                        )
                    comp_table_out = gr.Dataframe(
                        label="Ringkasan Kuantitatif Hasil Uji Foto",
                        interactive=False,
                    )

                with gr.Accordion("Bukti Konvergensi 50 Epochs & Spesifikasi Lengkap (16 Parameter)", open=False):
                    curve_selector = gr.Radio(
                        choices=["mAP50", "Validation Box Loss", "Validation Cls Loss"],
                        value="mAP50",
                        label="Metrik Histori Pelatihan 50 Epochs (Data Asli Checkpoint)",
                    )
                    checkpoint_curve_plot = gr.Plot(
                        value=build_checkpoint_curves_chart("mAP50"),
                        label="Progres Konvergensi 50 Epochs",
                    )
                    gr.Dataframe(
                        value=build_architecture_table_df(),
                        label="Tabel Spesifikasi Arsitektur, Hyperparameter GA & Validasi",
                        interactive=False,
                        wrap=True,
                    )

            # =========================================================================
            # TAB 3: QUANTITATIVE EXPERIMENT FINDINGS (ZERO NARRATIVE PARAGRAPHS)
            # =========================================================================
            with gr.Tab("Ringkasan Eksperimen"):
                gr.HTML(
                    """
                    <section class="impact-matrix" aria-label="Temuan kuantitatif tiap tahap eksperimen">
                        <div class="impact-row impact-header">
                            <span>Tahap Pipeline</span>
                            <span>Metode &amp; Parameter</span>
                            <span>Temuan &amp; Dampak Terukur</span>
                        </div>
                        <div class="impact-row">
                            <span class="impact-stage">1. Partisi Dataset</span>
                            <span class="impact-method">Stratified Split 80:20 (4 kelas)</span>
                            <span class="impact-finding">
                                <strong>128 citra latih &amp; 32 citra validasi:</strong>
                                <span>menjaga rasio kelas mobil, motor, bus, dan truk tetap proporsional di kedua subset.</span>
                            </span>
                        </div>
                        <div class="impact-row">
                            <span class="impact-stage">2. Denoising Citra</span>
                            <span class="impact-method">Conv2D AutoEncoder (15 epoch, σ=0.4)</span>
                            <span class="impact-finding">
                                <strong>Error MSE turun 74% (0.0795 ke 0.0207):</strong>
                                <span>mereduksi bintik noise sensor sebelum augmentasi data latih.</span>
                            </span>
                        </div>
                        <div class="impact-row">
                            <span class="impact-stage">3. Augmentasi Offline</span>
                            <span class="impact-method">Albumentations + YOLO BboxParams</span>
                            <span class="impact-finding">
                                <strong>Ekspansi 6x lipat (+768 citra latih):</strong>
                                <span>koordinat kotak batas ikut bertransformasi otomatis saat rotasi/flip.</span>
                            </span>
                        </div>
                        <div class="impact-row">
                            <span class="impact-stage">4. Tuning Hyperparameter</span>
                            <span class="impact-method">DEAP Genetic Algorithm (Pop=4, Gen=2)</span>
                            <span class="impact-finding">
                                <strong>Titik konvergensi berbeda:</strong>
                                <span>YOLOv12n optimal di resolusi 480px (LR 0.0063, Batch 8); YOLOv8n optimal di 640px (LR 0.0060, Batch 16).</span>
                            </span>
                        </div>
                        <div class="impact-row">
                            <span class="impact-stage">5. Pelacakan &amp; Kecepatan</span>
                            <span class="impact-method">ByteTrack + Kalibrasi Piksel + EMA</span>
                            <span class="impact-finding">
                                <strong>0 duplikasi hitung antar-frame:</strong>
                                <span>setiap kendaraan memegang 1 ID unik; laju km/h dihaluskan dengan Exponential Moving Average.</span>
                            </span>
                        </div>
                        <div class="impact-row">
                            <span class="impact-stage">6. Klasterisasi Kepadatan</span>
                            <span class="impact-method">Moving Avg (w=3) + KMeans (k=3)</span>
                            <span class="impact-finding">
                                <strong>Pengelompokan otomatis Lancar / Ramai / Padat:</strong>
                                <span>dilengkapi ambang batas pengaman agar video sepi tidak salah terklasifikasi sebagai Padat.</span>
                            </span>
                        </div>
                    </section>
                    """
                )

                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Plot(
                            value=build_autoencoder_loss_chart(),
                            label="Penurunan Error Rekonstruksi AutoEncoder",
                        )
                    with gr.Column(scale=1):
                        gr.Dataframe(
                            value=get_offline_augmentation_table(),
                            label="6 Variasi Kondisi Jalan pada Data Latih Offline",
                            interactive=False,
                            wrap=True,
                        )

        # =========================================================================
        # EVENT BINDINGS
        # =========================================================================
        run_btn.click(
            fn=run_video_analysis,
            inputs=[
                video_input,
                model_dropdown,
                conf_slider,
                iou_slider,
                interval_dropdown,
                mpp_slider,
                smooth_slider,
                max_frames_number,
            ],
            outputs=[
                takeaway_strip,
                video_output,
                plot_density,
                plot_classes,
                plot_speeds,
                export_group,
                dl_video,
                dl_ts_csv,
                dl_tracks_csv,
                df_tracks_out,
                df_clustered_out,
                session_cache,
            ],
        )

        # Instant re-aggregation without re-running YOLO video inference
        for trigger in (interval_dropdown, smooth_slider):
            trigger.change(
                fn=reaggregate_cached_session,
                inputs=[session_cache, interval_dropdown, smooth_slider],
                outputs=[
                    takeaway_strip,
                    plot_density,
                    df_clustered_out,
                    dl_ts_csv,
                    session_cache,
                ],
            )

        curve_selector.change(
            fn=build_checkpoint_curves_chart,
            inputs=[curve_selector],
            outputs=[checkpoint_curve_plot],
        )

        comp_btn.click(
            fn=run_side_by_side_comparison,
            inputs=[comp_img_in],
            outputs=[
                comp_results_group,
                comp_out_v12,
                comp_out_v8,
                comp_table_out,
                comp_note_html,
            ],
        )

    return demo


demo = create_app()


def main() -> None:
    demo.launch(
        theme=build_theme(),
        css=CUSTOM_CSS,
    )


if __name__ == "__main__":
    main()
