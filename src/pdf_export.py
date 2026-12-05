"""Minimal PDF writer for technical reports: text sections and PNG figures, A4 portrait.

Uses matplotlib's PdfPages, already a project dependency (no ReportLab needed).
It lays out content handed to it; it computes nothing and writes no numbers of its own.
"""
from __future__ import annotations

import textwrap
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

A4 = (8.27, 11.69)
_LINE_CHARS = 95
_LINES_PER_PAGE = 58
_TEXT, _TEXT_2 = "#191919", "#666666"


@dataclass
class Section:
    title: str
    body: str = ""
    figures: list[Path] = field(default_factory=list)
    figure_captions: list[str] = field(default_factory=list)


def _wrap(body: str) -> list[str]:
    lines: list[str] = []
    for paragraph in body.splitlines():
        lines.extend(textwrap.wrap(paragraph, _LINE_CHARS, break_long_words=True) or [""])
    return lines


def _text_page(pdf: PdfPages, heading: str | None, lines: list[str], footer: str) -> None:
    fig = plt.figure(figsize=A4)
    y = 0.94
    if heading:
        fig.text(0.08, y, heading, fontsize=14, color=_TEXT, weight="bold", va="top")
        y -= 0.04
    for line in lines:
        fig.text(0.08, y, line, fontsize=9, color=_TEXT, family="monospace", va="top")
        y -= 0.0145
    fig.text(0.08, 0.03, footer, fontsize=7, color=_TEXT_2)
    pdf.savefig(fig)
    plt.close(fig)


def _figure_page(pdf: PdfPages, image: Path, caption: str, footer: str) -> None:
    if not Path(image).is_file():
        raise FileNotFoundError(f"figure not found: {image}")
    fig = plt.figure(figsize=A4)
    ax = fig.add_axes([0.06, 0.18, 0.88, 0.74])
    ax.imshow(mpimg.imread(image))
    ax.axis("off")
    for i, line in enumerate(textwrap.wrap(caption, _LINE_CHARS)):
        fig.text(0.08, 0.15 - 0.016 * i, line, fontsize=9, color=_TEXT_2, va="top")
    fig.text(0.08, 0.03, footer, fontsize=7, color=_TEXT_2)
    pdf.savefig(fig)
    plt.close(fig)


def write_pdf(path: Path, title: str, sections: list[Section], subtitle: str = "") -> Path:
    """Write `sections` to `path` (title page, text pages, one page per figure). Returns the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    tmp = path.with_suffix(".tmp.pdf")
    with PdfPages(tmp, metadata={"Title": title}) as pdf:
        _text_page(pdf, title, _wrap(subtitle) + ["", f"Generated {stamp}"], title)
        for section in sections:
            lines = _wrap(section.body)
            for start in range(0, max(len(lines), 1), _LINES_PER_PAGE):
                _text_page(pdf, section.title if start == 0 else f"{section.title} (cont.)",
                           lines[start:start + _LINES_PER_PAGE], title)
            captions = section.figure_captions + [""] * (len(section.figures) - len(section.figure_captions))
            for image, caption in zip(section.figures, captions):
                _figure_page(pdf, image, caption, title)
    tmp.replace(path)
    return path
