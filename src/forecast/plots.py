"""Figures for the methods memo. Each function writes a PDF and a PNG."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .metrics import QUANTILES  # noqa: E402
from .models import MODEL_LABELS  # noqa: E402

ACCENT = "#1f4e79"
GREY = "#6b6b6b"
LIGHT = "#b5b5b5"
TEXT_WIDTH_IN = 6.0


def set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["CMU Serif", "Latin Modern Roman", "cmr10", "DejaVu Serif"],
            "mathtext.fontset": "cm",
            "axes.formatter.use_mathtext": True,
            "axes.unicode_minus": False,
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 9,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "lines.linewidth": 1.1,
            "legend.frameon": False,
            "figure.dpi": 150,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
        }
    )


def code(text: str) -> str:
    """Identifiers with underscores, set in math roman so the underscore survives
    in Computer Modern, which has no underscore glyph in text mode."""
    return "$\\mathrm{" + text.replace("_", "\\_") + "}$"


def _spread(values: dict[str, float], gap: float) -> dict[str, float]:
    """Nudge label positions apart so that no two are closer than `gap`."""
    order = sorted(values, key=values.get)
    placed: dict[str, float] = {}
    last = -np.inf
    for key in order:
        placed[key] = max(values[key], last + gap)
        last = placed[key]
    return placed


def _save(fig, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.pdf")
    fig.savefig(out_dir / f"{name}.png", dpi=220)
    plt.close(fig)


def folds(backtest: dict, chosen: str, out_dir: Path) -> None:
    """WRMSSE by fold for every model; the chosen model in the accent colour."""
    table = pd.DataFrame(backtest["folds"]).pivot(index="origin", columns="model", values="wrmsse")
    order = table.mean().sort_values(ascending=False).index
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN, 2.5))
    x = np.arange(len(table))
    styles: dict[str, dict] = {}
    for model in order:
        if model == chosen:
            style = {"color": ACCENT, "lw": 1.6, "zorder": 3}
        elif model == "seasonal_naive":
            style = {"color": GREY, "lw": 1.1, "ls": "--"}
        else:
            style = {"color": LIGHT, "lw": 0.9}
        ax.plot(x, table[model].to_numpy(), marker="o", ms=3, **style)
        styles[model] = style
    span = table.max().max() - table.min().min()
    label_y = _spread({m: table[m].iloc[-1] for m in order}, gap=0.055 * span)
    for model in order:
        ax.annotate(
            MODEL_LABELS[model],
            (x[-1], table[model].iloc[-1]),
            xytext=(x[-1] + 0.12, label_y[model]),
            textcoords="data",
            va="center",
            fontsize=8,
            color=styles[model]["color"],
        )
    ax.set_xticks(x, [code(f"d_{o + 1}") for o in table.index])
    ax.set_xlim(-0.2, len(x) - 1 + 1.6)
    ax.set_ylabel("WRMSSE (lower is better)")
    ax.set_xlabel("First day of backtest window")
    ax.axvspan(-0.2, 1.5, color="#f0f0f0", zorder=0, lw=0)
    ax.text(0.65, ax.get_ylim()[1], "tuning folds", ha="center", va="top", fontsize=7.5, color=GREY)
    _save(fig, out_dir, "fig_folds")


def calibration(intervals: dict, out_dir: Path) -> None:
    """Empirical against nominal coverage of weekly quantiles, both methods."""
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 2.4), sharey=True)
    styles = {
        "empirical": {"color": ACCENT, "marker": "o", "label": "Empirical scaled residuals"},
        "negative_binomial": {"color": GREY, "marker": "s", "label": "Negative binomial"},
    }
    for ax, period in zip(axes, ("daily", "weekly"), strict=True):
        ax.plot([0.45, 1], [0.45, 1], color=LIGHT, lw=0.8)
        for method, style in styles.items():
            cov = intervals["summary"][f"{period}_{method}"]["coverage"]
            ax.plot(QUANTILES, [cov[str(t)] for t in QUANTILES], ms=3.5, lw=1, **style)
        ax.set_title(f"{period.capitalize()} demand", loc="left")
        ax.set_xlabel("Nominal quantile")
        ax.set_xlim(0.45, 1.0)
        ax.set_ylim(0.45, 1.0)
    axes[0].set_ylabel("Share of outcomes at or below")
    axes[1].legend(loc="lower right")
    _save(fig, out_dir, "fig_calibration")


def examples(
    dates: pd.DatetimeIndex,
    histories: dict[str, np.ndarray],
    actual: dict[str, np.ndarray],
    point: dict[str, np.ndarray],
    upper: dict[str, np.ndarray],
    labels: dict[str, str],
    out_dir: Path,
) -> None:
    """Daily forecasts against actuals for a few items in the test window."""
    n = len(actual)
    fig, axes = plt.subplots(1, n, figsize=(TEXT_WIDTH_IN, 2.1))
    n_hist = len(next(iter(histories.values())))
    for ax, item in zip(axes, actual, strict=True):
        h = np.arange(-n_hist + 1, 1)
        f = np.arange(1, len(actual[item]) + 1)
        ax.plot(h, histories[item], color=LIGHT, lw=0.8)
        ax.fill_between(f, 0, upper[item], step="mid", color=ACCENT, alpha=0.12, lw=0)
        ax.plot(f, actual[item], color="black", lw=0.8, drawstyle="steps-mid")
        ax.plot(f, point[item], color=ACCENT, lw=1.3)
        ax.axvline(0.5, color=GREY, lw=0.6, ls=":")
        ax.set_title(labels[item], loc="left", fontsize=8.5)
        ax.set_xlabel("Day relative to origin")
    axes[0].set_ylabel("Units")
    _save(fig, out_dir, "fig_examples")


def department_total(dates, actual: np.ndarray, forecasts: dict[str, np.ndarray], out_dir: Path):
    """Daily department total in the test window."""
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN, 2.1))
    ax.plot(dates, actual.sum(axis=0), color="black", lw=1, label="Actual")
    colours = {0: ACCENT, 1: GREY}
    for k, (label, fc) in enumerate(forecasts.items()):
        ax.plot(
            dates,
            fc.sum(axis=0),
            color=colours[k],
            lw=1.2 if k == 0 else 1,
            ls="-" if k == 0 else "--",
            label=label,
        )
    ax.set_ylabel("Units, all 823 items")
    ax.legend(loc="upper left", ncols=3)
    ax.xaxis.set_major_locator(matplotlib.dates.WeekdayLocator(byweekday=0))
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%-d %b"))
    ax.set_xlabel("Test window, Mondays marked")
    _save(fig, out_dir, "fig_total")
