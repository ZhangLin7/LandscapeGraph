from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb


MM = 1 / 25.4

COLORS = {
    "ink": "#1D2925",
    "muted": "#6D7774",
    "grid": "#DDE2E0",
    "paper": "#FFFFFF",
    "wash": "#F3F5F3",
    "core": "#204A3A",
    "L1": "#204A3A",
    "L2": "#238A82",
    "L3": "#5F91BD",
    "L4": "#D18B43",
    "L5": "#8D7D93",
    "null": "#B9C1C3",
    "substitution": "#B64F4A",
    "substitution_light": "#E4B1A8",
    "emergent": "#4F7FA7",
    "pass": "#2F7D65",
    "fail": "#B7BEC0",
}

LEVEL_COLORS = [COLORS[f"L{i}"] for i in range(1, 6)]


def setup_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7,
            "axes.labelsize": 7.4,
            "axes.titlesize": 7.4,
            "xtick.labelsize": 6.6,
            "ytick.labelsize": 6.6,
            "legend.fontsize": 6.5,
            "axes.linewidth": 0.55,
            "axes.edgecolor": COLORS["ink"],
            "axes.labelcolor": COLORS["ink"],
            "xtick.color": COLORS["ink"],
            "ytick.color": COLORS["ink"],
            "text.color": COLORS["ink"],
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.035,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "path.simplify": True,
            "path.simplify_threshold": 0.1,
        }
    )


def new_figure(width_mm: float, height_mm: float, **kwargs):
    setup_style()
    return plt.figure(figsize=(width_mm * MM, height_mm * MM), **kwargs)


def clean_axis(ax, *, grid_axis: str | None = None, despine: bool = True) -> None:
    if grid_axis:
        ax.grid(axis=grid_axis, color=COLORS["grid"], linewidth=0.45, zorder=0)
        ax.set_axisbelow(True)
    if despine:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)


def panel_label(ax, label: str, x: float = -0.1, y: float = 1.04) -> None:
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        fontsize=9,
        fontweight="bold",
        va="bottom",
        ha="left",
        clip_on=False,
    )


def lighten(color: str, amount: float = 0.6) -> tuple[float, float, float]:
    rgb = to_rgb(color)
    return tuple(channel + (1 - channel) * amount for channel in rgb)


def export_figure(fig, stem: Path, *, dpi_tiff: int = 600) -> list[Path]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    outputs = [
        stem.with_suffix(".svg"),
        stem.with_suffix(".pdf"),
        stem.with_suffix(".tif"),
        stem.with_suffix(".png"),
    ]
    fig.savefig(outputs[0], format="svg")
    fig.savefig(outputs[1], format="pdf")
    fig.savefig(
        outputs[2],
        format="tiff",
        dpi=dpi_tiff,
        pil_kwargs={"compression": "tiff_lzw"},
    )
    fig.savefig(outputs[3], format="png", dpi=300)
    plt.close(fig)
    return outputs


def format_percent_axis(ax, axis: str = "y", decimals: int = 0) -> None:
    formatter = mpl.ticker.PercentFormatter(1.0, decimals=decimals)
    if axis == "y":
        ax.yaxis.set_major_formatter(formatter)
    else:
        ax.xaxis.set_major_formatter(formatter)


def direct_label(ax, x, y, text, color, *, dx=3, dy=0, ha="left", va="center", **kwargs):
    ax.annotate(
        text,
        (x, y),
        xytext=(dx, dy),
        textcoords="offset points",
        color=color,
        fontsize=6.6,
        fontweight="bold",
        ha=ha,
        va=va,
        clip_on=False,
        **kwargs,
    )

