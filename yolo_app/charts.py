from __future__ import annotations

import html
from typing import Any

import pandas as pd
import plotly.graph_objects as go

try:
    from yolo_app.clustering import DENSITY_COLORS, DENSITY_ORDER
    from yolo_app.model_loader import (
        MODEL_REGISTRY,
        get_checkpoint_training_history,
    )
except ImportError:
    from clustering import DENSITY_COLORS, DENSITY_ORDER
    from model_loader import (
        MODEL_REGISTRY,
        get_checkpoint_training_history,
    )

# Verified WCAG AA + OKLab CVD-safe Dark Instrument Tokens
SURFACE_BG = "#161b22"
PAGE_BG = "#0f1216"
TEXT_PRIMARY = "#f2f1ed"    # 15.31:1 on #161b22 (PASS AA normal & large)
TEXT_SECONDARY = "#b8b6ae"  # 8.52:1 on #161b22 (PASS AA normal & large)
TEXT_MUTED = "#94928b"      # 5.55:1 on #161b22 (PASS AA normal & large)
GRID_HAIRLINE = "#262e3b"
AXIS_LINE = "#3b4659"

# Categorical series slots (validated on #161b22 via validate_palette.js --pairs all)
SERIES_YOLOV12 = "#3987e5"  # Slot 1: Blue (4.75:1 vs surface)
SERIES_YOLOV8 = "#d95926"   # Slot 2: Vermilion (4.45:1 vs surface)
SERIES_ACCENT = "#199e70"   # Slot 3: Emerald/Aqua (5.08:1 vs surface)
SERIES_RAW = "#7d8590"      # Muted reference trace

# Secondary shape encoding for KMeans density scatter (never rely on color alone)
DENSITY_SYMBOLS: dict[str, str] = {
    "LANCAR": "circle",
    "RAMAI": "diamond",
    "PADAT": "square",
}

DENSITY_GLYPHS: dict[str, str] = {
    "LANCAR": "●",
    "RAMAI": "◆",
    "PADAT": "■",
}

CLASS_LABELS_ID: dict[str, str] = {
    "car": "Mobil",
    "motorcycle": "Motor",
    "bus": "Bus",
    "truck": "Truk",
}

FONT_STACK = '"IBM Plex Sans", Inter, system-ui, -apple-system, sans-serif'


def _apply_base_layout(
    fig: go.Figure,
    title: str,
    xaxis_title: str = "",
    yaxis_title: str = "",
    height: int = 330,
    hovermode: str = "closest",
    show_legend: bool = True,
) -> go.Figure:
    """Apply low-chrome, high-contrast instrument styling to a Plotly figure."""
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(family=FONT_STACK, size=13, color=TEXT_PRIMARY),
            x=0.01,
            xanchor="left",
            y=0.96,
        ),
        font=dict(family=FONT_STACK, size=12, color=TEXT_SECONDARY),
        paper_bgcolor=SURFACE_BG,
        plot_bgcolor=SURFACE_BG,
        height=height,
        margin=dict(l=50, r=20, t=54, b=44),
        hovermode=hovermode,
        hoverlabel=dict(
            bgcolor="#1c222b",
            bordercolor="#626e82",
            font=dict(family=FONT_STACK, size=12, color=TEXT_PRIMARY),
        ),
        showlegend=show_legend,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11, color=TEXT_SECONDARY),
        ),
        xaxis=dict(
            title=dict(text=xaxis_title, font=dict(size=11, color=TEXT_MUTED)),
            tickfont=dict(size=11, color=TEXT_MUTED),
            showgrid=False,
            linecolor=AXIS_LINE,
            linewidth=1,
            zeroline=False,
        ),
        yaxis=dict(
            title=dict(text=yaxis_title, font=dict(size=11, color=TEXT_MUTED)),
            tickfont=dict(size=11, color=TEXT_MUTED),
            showgrid=True,
            gridcolor=GRID_HAIRLINE,
            gridwidth=1,
            linecolor=AXIS_LINE,
            linewidth=1,
            zeroline=False,
        ),
    )
    return fig


def _empty_placeholder_chart(title: str, action_prompt: str, height: int = 310) -> go.Figure:
    """Return an explicit empty-state chart naming why it is empty and what action fills it."""
    fig = go.Figure()
    _apply_base_layout(fig, title=title, height=height, show_legend=False)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.add_annotation(
        text=action_prompt,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(family=FONT_STACK, size=12, color=TEXT_MUTED),
    )
    return fig


def render_takeaway_strip_html(
    summary: dict[str, Any] | None = None,
    clustered_df: pd.DataFrame | None = None,
    class_summary_df: pd.DataFrame | None = None,
    error_message: str | None = None,
) -> str:
    """
    Render an asymmetric headline insight strip instead of 4 equal stat cards.
    Left focal area states the synthesized traffic takeaway in plain Indonesian;
    right ledger presents aligned tabular numbers. Supports empty, error, and populated states (R-27).
    """
    if error_message:
        safe_err = html.escape(error_message)
        return f"""
        <section class="takeaway-strip takeaway-error" role="alert" aria-live="polite">
            <div class="takeaway-main">
                <div class="takeaway-kicker">
                    <span class="state-chip state-chip-padat">■ GAGAL MEMPROSES</span>
                </div>
                <h2 class="takeaway-headline">Video belum dapat dianalisis</h2>
                <p class="takeaway-sub">{safe_err}</p>
            </div>
        </section>
        """

    if not summary:
        return """
        <section class="takeaway-strip" aria-live="polite">
            <div class="takeaway-main">
                <div class="takeaway-kicker">
                    <span class="state-chip state-chip-neutral">BELUM ADA DATA VIDEO</span>
                </div>
                <h2 class="takeaway-headline">Unggah video jalan raya lalu klik Proses Video</h2>
                <p class="takeaway-sub">
                    Sistem akan mengekstrak jumlah kendaraan unik (ByteTrack), estimasi kecepatan (km/h), dan fase kepadatan (KMeans).
                </p>
            </div>
            <div class="takeaway-metrics" aria-label="Metrik sesi">
                <div class="metric-cell">
                    <span class="metric-label">Kendaraan Unik</span>
                    <span class="metric-num">0</span>
                </div>
                <div class="metric-cell">
                    <span class="metric-label">Laju Rata-rata</span>
                    <span class="metric-num">0.0 <small>km/h</small></span>
                </div>
                <div class="metric-cell">
                    <span class="metric-label">Kecepatan Proses</span>
                    <span class="metric-num">0.0 <small>FPS</small></span>
                </div>
            </div>
        </section>
        """

    unique_total = int(summary.get("total_unique_vehicles", 0))
    duration_sec = float(summary.get("duration_sec", 0.0))
    frames_proc = int(summary.get("frames_processed", 0))
    avg_speed = float(summary.get("avg_speed_kmh", 0.0))
    max_speed = float(summary.get("max_speed_kmh", 0.0))
    condition = str(summary.get("dominant_condition", "LANCAR")).upper()
    infer_fps = float(summary.get("avg_inference_fps", 0.0))
    infer_ms = float(summary.get("avg_inference_ms", 0.0))

    glyph = DENSITY_GLYPHS.get(condition, "●")
    chip_class = {
        "LANCAR": "state-chip-lancar",
        "RAMAI": "state-chip-ramai",
        "PADAT": "state-chip-padat",
    }.get(condition, "state-chip-lancar")

    # Synthesize plain-language insight from actual detections
    if unique_total == 0:
        headline_text = "Tidak ada kendaraan terdeteksi pada ambang keyakinan saat ini"
        sub_text = (
            f" telah diperiksa {frames_proc:,} frame ({duration_sec:.1f} detik). "
            "Turunkan nilai Confidence ke 0.25-0.35 jika objek di video berukuran kecil."
        ).strip()
    else:
        dom_text = ""
        if class_summary_df is not None and not class_summary_df.empty:
            top_row = class_summary_df.sort_values("unique_count", ascending=False).iloc[0]
            raw_cls = str(top_row["class_name"]).lower()
            cls_id_name = CLASS_LABELS_ID.get(raw_cls, raw_cls.capitalize())
            top_cnt = int(top_row["unique_count"])
            share_pct = round((top_cnt / max(1, unique_total)) * 100)
            dom_text = f", didominasi {cls_id_name.lower()} ({share_pct}%)"

        cond_word = {"LANCAR": "Arus lancar", "RAMAI": "Arus ramai", "PADAT": "Arus padat"}.get(
            condition, f"Arus {condition.lower()}"
        )
        headline_text = f"{cond_word}: {unique_total:,} kendaraan unik melintas{dom_text}"

        peak_part = ""
        if clustered_df is not None and not clustered_df.empty and "active_vehicles" in clustered_df.columns:
            time_col = clustered_df.columns[0]
            peak_idx = clustered_df["active_vehicles"].idxmax()
            peak_val = float(clustered_df.loc[peak_idx, "active_vehicles"])
            peak_t = clustered_df.loc[peak_idx, time_col]
            peak_part = f"Puncak kepadatan {peak_val:.1f} kendaraan aktif (interval {peak_t}) · "

        sub_text = (
            f"{peak_part}Laju puncak {max_speed:.1f} km/h · "
            f"Durasi rekaman {duration_sec:.1f} detik ({frames_proc:,} frame)"
        )

    return f"""
    <section class="takeaway-strip" aria-live="polite">
        <div class="takeaway-main">
            <div class="takeaway-kicker">
                <span class="state-chip {chip_class}">{glyph} STATUS DOMINAN: {html.escape(condition)}</span>
            </div>
            <h2 class="takeaway-headline">{html.escape(headline_text)}</h2>
            <p class="takeaway-sub">{html.escape(sub_text)}</p>
        </div>
        <div class="takeaway-metrics" aria-label="Metrik utama hasil video">
            <div class="metric-cell">
                <span class="metric-label">Kendaraan Unik</span>
                <span class="metric-num">{unique_total:,}</span>
            </div>
            <div class="metric-cell">
                <span class="metric-label">Laju Rata-rata</span>
                <span class="metric-num">{avg_speed:.1f} <small>km/h</small></span>
            </div>
            <div class="metric-cell">
                <span class="metric-label">Throughput ({infer_ms:.0f} ms)</span>
                <span class="metric-num">{infer_fps:.1f} <small>FPS</small></span>
            </div>
        </div>
    </section>
    """


def render_kpi_cards_html(summary: dict[str, Any] | None = None) -> str:
    """Backward-compatible wrapper returning the insight takeaway strip."""
    return render_takeaway_strip_html(summary=summary)


def build_density_timeline_chart(
    clustered_df: pd.DataFrame | None,
    cluster_meta: dict[str, Any] | None = None,
    analysis_choice: str = "Per Detik",
) -> go.Figure:
    """
    Unified full-width chart combining smoothed active traffic trend with KMeans density
    cluster phases (dual-encoded with color + distinct marker shapes) and centroid lines.
    """
    if clustered_df is None or clustered_df.empty:
        return _empty_placeholder_chart(
            title="Garis Waktu Kepadatan & Fase KMeans (Lancar, Ramai, Padat)",
            action_prompt="Unggah rekaman video lalu klik Proses Video untuk memetakan tren kepadatan dan klaster KMeans.",
            height=330,
        )

    time_col = clustered_df.columns[0]
    x_vals = clustered_df[time_col]

    peak_idx = clustered_df["smoothed_count"].idxmax()
    peak_val = float(clustered_df.loc[peak_idx, "smoothed_count"])
    peak_time = clustered_df.loc[peak_idx, time_col]

    total_intervals = max(1, len(clustered_df))
    counts = {c: int((clustered_df["condition"] == c).sum()) for c in DENSITY_ORDER}
    dom_cond = max(counts.items(), key=lambda kv: kv[1])[0]
    dom_pct = round((counts[dom_cond] / total_intervals) * 100)
    padat_n = counts.get("PADAT", 0)

    if peak_val <= 0:
        title = f"Nol kendaraan aktif tercatat sepanjang interval ({analysis_choice})"
    elif padat_n > 0 and dom_cond != "PADAT":
        title = (
            f"Puncak di interval {peak_time} ({peak_val:.1f} aktif) · "
            f"{dom_pct}% durasi {dom_cond.capitalize()}, {padat_n} interval Padat"
        )
    else:
        title = (
            f"Puncak di interval {peak_time} ({peak_val:.1f} aktif) · "
            f"{dom_pct}% durasi berada pada fase {dom_cond.capitalize()}"
        )

    fig = go.Figure()

    # Subtle raw count reference line
    fig.add_trace(
        go.Scatter(
            x=x_vals,
            y=clustered_df["active_vehicles"],
            mode="lines",
            name="Aktif Aktual",
            line=dict(color=SERIES_RAW, width=1.2, dash="dot"),
            opacity=0.55,
            hovertemplate=f"{analysis_choice}: %{{x}}<br>Aktif Aktual: %{{y:.2f}}<extra></extra>",
        )
    )

    # Continuous smoothed trend line
    fig.add_trace(
        go.Scatter(
            x=x_vals,
            y=clustered_df["smoothed_count"],
            mode="lines",
            name="Tren Moving Avg",
            line=dict(color="#626e82", width=2.0),
            hoverinfo="skip",
        )
    )

    # KMeans phase markers overlaid directly on the trend curve (color + shape dual encoding)
    for cond in DENSITY_ORDER:
        sub = clustered_df[clustered_df["condition"] == cond]
        if sub.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=sub[time_col],
                y=sub["smoothed_count"],
                mode="markers",
                name=f"{DENSITY_GLYPHS.get(cond, '')} {cond}",
                marker=dict(
                    size=10,
                    symbol=DENSITY_SYMBOLS.get(cond, "circle"),
                    color=DENSITY_COLORS.get(cond, SERIES_YOLOV12),
                    line=dict(width=1.8, color=SURFACE_BG),
                ),
                customdata=sub[["active_vehicles", "unique_vehicles"]],
                hovertemplate=(
                    f"<b>Fase: {cond}</b><br>"
                    f"{analysis_choice}: %{{x}}<br>"
                    "Kepadatan Diperhalus: %{y:.2f}<br>"
                    "Aktif Aktual: %{customdata[0]:.2f}<br>"
                    "Kendaraan Unik Lewat: %{customdata[1]}<extra></extra>"
                ),
            )
        )

    centroids = (cluster_meta or {}).get("centroids", {})
    for cond, c_val in centroids.items():
        fig.add_hline(
            y=float(c_val),
            line_width=1,
            line_color=DENSITY_COLORS.get(cond, AXIS_LINE),
            opacity=0.34,
            annotation_text=f"Pusat {cond}: {float(c_val):.1f}",
            annotation_position="top right",
            annotation_font=dict(size=10, color=TEXT_MUTED),
        )

    return _apply_base_layout(
        fig,
        title=title,
        xaxis_title=f"Interval Waktu ({analysis_choice})",
        yaxis_title="Kendaraan Aktif per Frame",
        height=330,
        hovermode="closest",
        show_legend=True,
    )


def build_timeseries_chart(
    clustered_df: pd.DataFrame | None,
    analysis_choice: str = "Per Detik",
) -> go.Figure:
    """Line chart showing peak active traffic over intervals."""
    if clustered_df is None or clustered_df.empty:
        return _empty_placeholder_chart(
            title="Fluktuasi Kepadatan Kendaraan Aktif",
            action_prompt="Unggah rekaman video lalu klik Proses Video untuk memetakan fluktuasi kendaraan aktif.",
        )

    time_col = clustered_df.columns[0]
    x_vals = clustered_df[time_col]

    peak_idx = clustered_df["smoothed_count"].idxmax()
    peak_val = float(clustered_df.loc[peak_idx, "smoothed_count"])
    peak_time = clustered_df.loc[peak_idx, time_col]
    mean_val = float(clustered_df["active_vehicles"].mean())

    if peak_val <= 0:
        title = f"Tidak ada kendaraan aktif terdeteksi sepanjang interval ({analysis_choice})"
    else:
        title = (
            f"Puncak kepadatan di interval {peak_time} "
            f"({peak_val:.1f} kendaraan aktif, rata-rata {mean_val:.1f})"
        )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x_vals,
            y=clustered_df["active_vehicles"],
            mode="lines+markers",
            name="Aktif Aktual",
            line=dict(color=SERIES_RAW, width=1.4),
            marker=dict(size=5, color=SERIES_RAW),
            opacity=0.65,
            hovertemplate=f"{analysis_choice}: %{{x}}<br>Aktif Aktual: %{{y:.2f}}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_vals,
            y=clustered_df["smoothed_count"],
            mode="lines+markers",
            name="Tren Diperhalus (Moving Avg)",
            line=dict(color=SERIES_YOLOV12, width=2.4),
            marker=dict(
                size=7,
                color=SERIES_YOLOV12,
                line=dict(width=1.5, color=SURFACE_BG),
            ),
            hovertemplate=f"{analysis_choice}: %{{x}}<br>Tren Diperhalus: %{{y:.2f}}<extra></extra>",
        )
    )

    return _apply_base_layout(
        fig,
        title=title,
        xaxis_title=f"Interval Waktu ({analysis_choice})",
        yaxis_title="Kendaraan Aktif per Frame",
        hovermode="x unified",
        show_legend=True,
    )


def build_kmeans_scatter_chart(
    clustered_df: pd.DataFrame | None,
    cluster_meta: dict[str, Any] | None = None,
    analysis_choice: str = "Per Detik",
) -> go.Figure:
    """
    Scatter plot answering how traffic duration splits across Lancar, Ramai, and Padat
    using dual visual encoding (CVD-safe color + distinct marker shape + centroid lines).
    """
    if clustered_df is None or clustered_df.empty:
        return _empty_placeholder_chart(
            title="Sebaran Fase Kepadatan KMeans (Lancar, Ramai, Padat)",
            action_prompt="Unggah rekaman video lalu klik Proses Video untuk mengelompokkan fase kepadatan.",
        )

    total_intervals = max(1, len(clustered_df))
    counts = {c: int((clustered_df["condition"] == c).sum()) for c in DENSITY_ORDER}
    dom_cond = max(counts.items(), key=lambda kv: kv[1])[0]
    dom_pct = round((counts[dom_cond] / total_intervals) * 100)
    padat_n = counts.get("PADAT", 0)

    if padat_n > 0 and dom_cond != "PADAT":
        title = f"{dom_pct}% interval tergolong {dom_cond.capitalize()}, fase Padat muncul di {padat_n} interval"
    elif dom_cond == "PADAT":
        title = f"Fase Padat mendominasi {dom_pct}% durasi ({padat_n} dari {total_intervals} interval)"
    else:
        title = f"{dom_pct}% durasi berada pada fase {dom_cond.capitalize()} (0 interval Padat)"

    time_col = clustered_df.columns[0]
    fig = go.Figure()

    for cond in DENSITY_ORDER:
        sub = clustered_df[clustered_df["condition"] == cond]
        if sub.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=sub[time_col],
                y=sub["smoothed_count"],
                mode="markers",
                name=cond,
                marker=dict(
                    size=10,
                    symbol=DENSITY_SYMBOLS.get(cond, "circle"),
                    color=DENSITY_COLORS.get(cond, SERIES_YOLOV12),
                    line=dict(width=1.8, color=SURFACE_BG),
                ),
                customdata=sub[["active_vehicles", "unique_vehicles"]],
                hovertemplate=(
                    f"<b>Status: {cond}</b><br>"
                    f"{analysis_choice}: %{{x}}<br>"
                    "Kepadatan Diperhalus: %{y:.2f}<br>"
                    "Aktif Aktual: %{customdata[0]:.2f}<br>"
                    "Kendaraan Unik Lewat: %{customdata[1]}<extra></extra>"
                ),
            )
        )

    centroids = (cluster_meta or {}).get("centroids", {})
    for cond, c_val in centroids.items():
        fig.add_hline(
            y=float(c_val),
            line_width=1,
            line_color=DENSITY_COLORS.get(cond, AXIS_LINE),
            opacity=0.38,
            annotation_text=f"Pusat {cond}: {float(c_val):.1f}",
            annotation_position="top right",
            annotation_font=dict(size=10, color=TEXT_MUTED),
        )

    return _apply_base_layout(
        fig,
        title=title,
        xaxis_title=f"Interval Waktu ({analysis_choice})",
        yaxis_title="Kepadatan Diperhalus",
        hovermode="closest",
        show_legend=True,
    )


def build_class_distribution_chart(class_summary_df: pd.DataFrame | None) -> go.Figure:
    """Ranked bar chart answering which vehicle class dominates unique traffic."""
    if class_summary_df is None or class_summary_df.empty:
        return _empty_placeholder_chart(
            title="Komposisi Kelas Kendaraan Unik",
            action_prompt="Proporsi mobil, motor, bus, dan truk akan tampil setelah video diproses.",
        )

    df = class_summary_df.sort_values("unique_count", ascending=False).reset_index(drop=True)
    total_u = max(1, int(df["unique_count"].sum()))
    top_cls_raw = str(df.loc[0, "class_name"]).lower()
    top_cls_label = CLASS_LABELS_ID.get(top_cls_raw, top_cls_raw.capitalize())
    top_cnt = int(df.loc[0, "unique_count"])
    top_pct = round((top_cnt / total_u) * 100)

    title = f"{top_cls_label} menyumbang {top_pct}% arus ({top_cnt} dari {total_u} kendaraan unik)"
    max_y = max(1, int(df["unique_count"].max()))

    x_labels = [
        CLASS_LABELS_ID.get(str(c).lower(), str(c).capitalize())
        for c in df["class_name"]
    ]

    fig = go.Figure(
        go.Bar(
            x=x_labels,
            y=df["unique_count"],
            marker=dict(
                color=SERIES_YOLOV12,
                cornerradius=4,
            ),
            text=df["unique_count"],
            textposition="outside",
            textfont=dict(size=12, color=TEXT_PRIMARY),
            customdata=df[["avg_speed_kmh", "max_speed_kmh", "avg_confidence"]],
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Kendaraan Unik: %{y}<br>"
                "Laju Rata-rata: %{customdata[0]:.1f} km/h<br>"
                "Laju Puncak: %{customdata[1]:.1f} km/h<br>"
                "Rata-rata Keyakinan: %{customdata[2]:.3f}<extra></extra>"
            ),
            showlegend=False,
        )
    )

    _apply_base_layout(
        fig,
        title=title,
        xaxis_title="Kelas Kendaraan",
        yaxis_title="Jumlah Kendaraan Unik",
        show_legend=False,
    )
    fig.update_yaxes(range=[0, max_y * 1.24])
    fig.update_layout(bargap=0.36)
    return fig


def build_speed_profile_chart(vehicle_tracks_df: pd.DataFrame | None) -> go.Figure:
    """Histogram answering what speed range vehicles travel at."""
    if vehicle_tracks_df is None or vehicle_tracks_df.empty:
        return _empty_placeholder_chart(
            title="Profil Distribusi Kecepatan Kendaraan (km/h)",
            action_prompt="Distribusi kecepatan per kendaraan akan tampil setelah video diproses.",
        )

    mean_spd = float(vehicle_tracks_df["avg_speed_kmh"].mean())
    max_spd = float(vehicle_tracks_df["max_speed_kmh"].max())
    title = f"Rata-rata laju kendaraan {mean_spd:.1f} km/h (puncak tercatat {max_spd:.1f} km/h)"

    fig = go.Figure(
        go.Histogram(
            x=vehicle_tracks_df["avg_speed_kmh"],
            nbinsx=min(12, max(5, len(vehicle_tracks_df))),
            marker=dict(
                color=SERIES_ACCENT,
                line=dict(width=2, color=SURFACE_BG),
            ),
            hovertemplate="Rentang Laju: %{x} km/h<br>Jumlah Kendaraan: %{y}<extra></extra>",
            showlegend=False,
        )
    )

    fig.add_vline(
        x=mean_spd,
        line_width=1.5,
        line_color=TEXT_PRIMARY,
        opacity=0.8,
        annotation_text=f"Rata-rata: {mean_spd:.1f} km/h",
        annotation_position="top right",
        annotation_font=dict(size=11, color=TEXT_PRIMARY),
    )

    return _apply_base_layout(
        fig,
        title=title,
        xaxis_title="Kecepatan Rata-rata per ID Kendaraan (km/h)",
        yaxis_title="Jumlah Kendaraan Unik",
        show_legend=False,
    )


def build_benchmark_metrics_chart() -> go.Figure:
    """Grouped bar chart answering the core precision vs recall trade-off."""
    v12 = MODEL_REGISTRY["YOLOv12n (GA-Optimized)"]["validation_metrics"]
    v8 = MODEL_REGISTRY["YOLOv8n (GA-Optimized)"]["validation_metrics"]
    metrics = ["mAP50", "mAP50-95", "Precision", "Recall"]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="YOLOv12n (480px)",
            x=metrics,
            y=[v12[m] for m in metrics],
            marker=dict(color=SERIES_YOLOV12, cornerradius=4),
            text=[f"{v12[m]*100:.1f}%" for m in metrics],
            textposition="outside",
            textfont=dict(size=11, color=TEXT_PRIMARY),
            hovertemplate="<b>YOLOv12n</b><br>%{x}: %{y:.4f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="YOLOv8n (640px)",
            x=metrics,
            y=[v8[m] for m in metrics],
            marker=dict(color=SERIES_YOLOV8, cornerradius=4),
            text=[f"{v8[m]*100:.1f}%" for m in metrics],
            textposition="outside",
            textfont=dict(size=11, color=TEXT_SECONDARY),
            hovertemplate="<b>YOLOv8n</b><br>%{x}: %{y:.4f}<extra></extra>",
        )
    )

    _apply_base_layout(
        fig,
        title="YOLOv12n unggul ketepatan (+9.0% Presisi), YOLOv8n unggul tangkapan (+8.5% Recall)",
        xaxis_title="Metrik Validasi",
        yaxis_title="Skor (0.0 sampai 1.0)",
        height=340,
        show_legend=True,
    )
    fig.update_layout(barmode="group", bargap=0.28, bargroupgap=0.08)
    fig.update_yaxes(range=[0, 1.09])
    return fig


def build_per_class_map_chart() -> go.Figure:
    """Grouped bar chart answering which vehicle classes are easiest and hardest to detect."""
    v12_cls = MODEL_REGISTRY["YOLOv12n (GA-Optimized)"]["per_class_map50"]
    v8_cls = MODEL_REGISTRY["YOLOv8n (GA-Optimized)"]["per_class_map50"]
    classes = ["bus", "car", "motorcycle", "truck"]
    labels = [CLASS_LABELS_ID.get(c, c.capitalize()) for c in classes]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="YOLOv12n (480px)",
            x=labels,
            y=[v12_cls[c] for c in classes],
            marker=dict(color=SERIES_YOLOV12, cornerradius=4),
            text=[f"{v12_cls[c]*100:.1f}%" for c in classes],
            textposition="outside",
            textfont=dict(size=11, color=TEXT_PRIMARY),
            hovertemplate="<b>YOLOv12n</b><br>%{x}: mAP50 = %{y:.3f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="YOLOv8n (640px)",
            x=labels,
            y=[v8_cls[c] for c in classes],
            marker=dict(color=SERIES_YOLOV8, cornerradius=4),
            text=[f"{v8_cls[c]*100:.1f}%" for c in classes],
            textposition="outside",
            textfont=dict(size=11, color=TEXT_SECONDARY),
            hovertemplate="<b>YOLOv8n</b><br>%{x}: mAP50 = %{y:.3f}<extra></extra>",
        )
    )

    _apply_base_layout(
        fig,
        title="Bus, mobil, dan motor melampaui 92% mAP50; truk tersulit (51.1% vs 60.6%)",
        xaxis_title="Kelas Kendaraan",
        yaxis_title="mAP50",
        height=340,
        show_legend=True,
    )
    fig.update_layout(barmode="group", bargap=0.28, bargroupgap=0.08)
    fig.update_yaxes(range=[0, 1.12])
    return fig


def build_checkpoint_curves_chart(metric_mode: str = "mAP50") -> go.Figure:
    """Plot real 50-epoch training/validation curves with insight-first titles."""
    df12 = get_checkpoint_training_history("YOLOv12n (GA-Optimized)")
    df8 = get_checkpoint_training_history("YOLOv8n (GA-Optimized)")

    col_map = {
        "mAP50": (
            "metrics/mAP50(B)",
            "YOLOv8n naik lebih cepat di 15 epoch awal, keduanya stabil di atas 84% pada epoch 50",
        ),
        "Validation Box Loss": (
            "val/box_loss",
            "Box loss turun konsisten tanpa tanda overfitting hingga epoch ke-50",
        ),
        "Validation Cls Loss": (
            "val/cls_loss",
            "Classification loss konvergen di bawah 0.65 mulai epoch ke-35",
        ),
    }
    col_name, title = col_map.get(metric_mode, col_map["mAP50"])

    if df12.empty or df8.empty or col_name not in df12.columns:
        return _empty_placeholder_chart(title, "Data histori checkpoint tidak tersedia.")

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df12["epoch"],
            y=df12[col_name],
            mode="lines",
            name="YOLOv12n (best_v12.pt)",
            line=dict(color=SERIES_YOLOV12, width=2.3),
            hovertemplate="Epoch %{x}<br>YOLOv12n: %{y:.4f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df8["epoch"],
            y=df8[col_name],
            mode="lines",
            name="YOLOv8n (best_v8.pt)",
            line=dict(color=SERIES_YOLOV8, width=2.3),
            hovertemplate="Epoch %{x}<br>YOLOv8n: %{y:.4f}<extra></extra>",
        )
    )

    return _apply_base_layout(
        fig,
        title=title,
        xaxis_title="Epoch Pelatihan (1 sampai 50)",
        yaxis_title=metric_mode,
        height=330,
        hovermode="x unified",
        show_legend=True,
    )


def build_autoencoder_loss_chart() -> go.Figure:
    """Plot 15-epoch Denoising AutoEncoder MSE progression with direct reduction insight."""
    epochs = list(range(1, 16))
    train_loss = [
        0.0922, 0.0843, 0.0740, 0.0588, 0.0443,
        0.0364, 0.0341, 0.0309, 0.0284, 0.0278,
        0.0260, 0.0249, 0.0238, 0.0230, 0.0225,
    ]
    val_loss = [
        0.0795, 0.0727, 0.0598, 0.0460, 0.0367,
        0.0336, 0.0313, 0.0276, 0.0270, 0.0251,
        0.0241, 0.0227, 0.0219, 0.0215, 0.0207,
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=train_loss,
            mode="lines+markers",
            name="Train MSE",
            line=dict(color=SERIES_RAW, width=2),
            marker=dict(size=6, color=SERIES_RAW),
            hovertemplate="Epoch %{x}<br>Train MSE: %{y:.4f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=val_loss,
            mode="lines+markers",
            name="Validation MSE",
            line=dict(color=SERIES_ACCENT, width=2.5),
            marker=dict(size=7, color=SERIES_ACCENT, line=dict(width=1.5, color=SURFACE_BG)),
            hovertemplate="Epoch %{x}<br>Val MSE: %{y:.4f}<extra></extra>",
        )
    )

    return _apply_base_layout(
        fig,
        title="AutoEncoder memangkas error noise citra (MSE) sebesar 74% (0.0795 ke 0.0207)",
        xaxis_title="Epoch (1 sampai 15)",
        yaxis_title="Mean Squared Error (MSE)",
        height=315,
        hovermode="x unified",
        show_legend=True,
    )
