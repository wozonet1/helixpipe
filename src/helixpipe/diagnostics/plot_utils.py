from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "helixpipe-matplotlib")
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .context import DiagnosticContext
from .report import DiagnosticPlot

PlotOutput = tuple[list[DiagnosticPlot], list[str]]


@dataclass(frozen=True)
class PlotStyle:
    width: float = 8.0
    height: float = 4.8
    dpi: int = 160
    color: str = "#4C78A8"
    grid: bool = True


def _finalize_plot(output_path: Path, style: PlotStyle) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if style.grid:
        plt.grid(axis="both", alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=style.dpi, bbox_inches="tight")
    plt.close()


def _relative_path(output_path: Path, relative_path: Optional[str]) -> str:
    return relative_path if relative_path is not None else output_path.name


def _plot_style(ctx: DiagnosticContext) -> PlotStyle:
    dpi = 160
    if ctx.config is not None:
        try:
            dpi = int(getattr(ctx.config.diagnostics.output, "plot_dpi", dpi))
        except Exception:
            dpi = 160
    return PlotStyle(dpi=dpi)


def _plot_filename(ctx: DiagnosticContext, name: str) -> str:
    plot_format = (ctx.artifact_format or "png").lstrip(".")
    return f"{ctx.stage}_{name}.{plot_format}"


def _plot_relative_path(ctx: DiagnosticContext, filename: str) -> str:
    relative_dir = ctx.artifact_relative_dir.strip("/")
    if not relative_dir:
        return filename
    return f"{relative_dir}/{filename}"


def save_bar_chart(
    df: pd.DataFrame,
    *,
    x: str,
    y: str,
    output_path: Path,
    title: str,
    relative_path: Optional[str] = None,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    top_k: Optional[int] = None,
    sort_by: Optional[str] = None,
    horizontal: bool = True,
    log_x: bool = False,
    log_y: bool = False,
    style: Optional[PlotStyle] = None,
    alt_text: Optional[str] = None,
) -> DiagnosticPlot:
    style = style or PlotStyle()
    plot_df = df.copy()
    if sort_by is not None and sort_by in plot_df.columns:
        plot_df = plot_df.sort_values(sort_by, ascending=False)
    if top_k is not None:
        plot_df = plot_df.head(top_k)

    fig, ax = plt.subplots(figsize=(style.width, style.height))
    if horizontal:
        ax.barh(plot_df[y].astype(str), plot_df[x], color=style.color)
        ax.invert_yaxis()
        ax.set_xlabel(xlabel or x)
        ax.set_ylabel(ylabel or y)
        if log_x:
            ax.set_xscale("log")
    else:
        ax.bar(plot_df[x].astype(str), plot_df[y], color=style.color)
        ax.set_xlabel(xlabel or x)
        ax.set_ylabel(ylabel or y)
        ax.tick_params(axis="x", rotation=35)
        if log_y:
            ax.set_yscale("log")
    ax.set_title(title)
    if log_y and horizontal:
        ax.set_yscale("log")
    if log_x and not horizontal:
        ax.set_xscale("log")

    _finalize_plot(output_path, style)
    return DiagnosticPlot(
        name=output_path.stem,
        path=_relative_path(output_path, relative_path),
        title=title,
        alt_text=alt_text or title,
        kind="bar",
    )


def save_histogram(
    values: pd.Series,
    *,
    output_path: Path,
    title: str,
    relative_path: Optional[str] = None,
    bins: int = 50,
    xlabel: Optional[str] = None,
    ylabel: str = "Count",
    log_x: bool = False,
    log_y: bool = False,
    style: Optional[PlotStyle] = None,
    alt_text: Optional[str] = None,
) -> DiagnosticPlot:
    style = style or PlotStyle()
    numeric_values = pd.to_numeric(values, errors="coerce").dropna()

    fig, ax = plt.subplots(figsize=(style.width, style.height))
    ax.hist(numeric_values, bins=bins, color=style.color)
    ax.set_title(title)
    ax.set_xlabel(str(xlabel or values.name or "Value"))
    ax.set_ylabel(ylabel)
    if log_x:
        ax.set_xscale("log")
    if log_y:
        ax.set_yscale("log")

    _finalize_plot(output_path, style)
    return DiagnosticPlot(
        name=output_path.stem,
        path=_relative_path(output_path, relative_path),
        title=title,
        alt_text=alt_text or title,
        kind="histogram",
    )


def render_bar_plot(
    ctx: DiagnosticContext,
    df: pd.DataFrame,
    *,
    name: str,
    x: str,
    y: str,
    title: str,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    top_k: Optional[int] = None,
    sort_by: Optional[str] = None,
    horizontal: bool = True,
    log_x: bool = False,
    log_y: bool = False,
) -> PlotOutput:
    if ctx.artifact_dir is None or df.empty:
        return [], []
    filename = _plot_filename(ctx, name)
    try:
        plot = save_bar_chart(
            df,
            x=x,
            y=y,
            output_path=ctx.artifact_dir / filename,
            relative_path=_plot_relative_path(ctx, filename),
            title=title,
            xlabel=xlabel,
            ylabel=ylabel,
            top_k=top_k,
            sort_by=sort_by,
            horizontal=horizontal,
            log_x=log_x,
            log_y=log_y,
            style=_plot_style(ctx),
        )
        return [plot], []
    except Exception as exc:
        return [], [f"Failed to render plot '{name}': {exc}"]


def render_histogram(
    ctx: DiagnosticContext,
    values: pd.Series,
    *,
    name: str,
    title: str,
    xlabel: Optional[str] = None,
    bins: int = 50,
    log_x: bool = False,
    log_y: bool = False,
) -> PlotOutput:
    if ctx.artifact_dir is None or values.empty:
        return [], []
    filename = _plot_filename(ctx, name)
    try:
        plot = save_histogram(
            values,
            output_path=ctx.artifact_dir / filename,
            relative_path=_plot_relative_path(ctx, filename),
            title=title,
            xlabel=xlabel,
            bins=bins,
            log_x=log_x,
            log_y=log_y,
            style=_plot_style(ctx),
        )
        return [plot], []
    except Exception as exc:
        return [], [f"Failed to render plot '{name}': {exc}"]
