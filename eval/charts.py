"""Before/after bar charts as plain SVG files, so no chart library is needed."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from html import escape

WIDTH, LEFT, PLOT, BAR, ROW = 680, 190, 380, 22, 32
TEXT, QUIET, GRID, SURFACE = "#191919", "#666666", "#e4e4e4", "#ffffff"
COLORS = {"Before": "#257de0", "After": "#f47230"}


@dataclass(frozen=True)
class Bar:
    """One bar. ``interval`` is drawn as a thin line with end marks."""

    side: str  # "Before" or "After"
    note: str  # shown next to the side, for example "12 of 30"
    value: float
    interval: tuple[float, float] | None = None


def _step(highest: float) -> float:
    """A round distance between grid lines, for about four of them."""
    rough = highest / 4
    unit = 10 ** math.floor(math.log10(rough))
    return next(unit * n for n in (1, 2, 2.5, 5, 10) if unit * n >= rough)


def bar_chart(title: str, subtitle: str, groups: dict[str, list[Bar]], text: Callable[[float], str]) -> str:
    """Horizontal bars from zero. ``groups`` maps a heading (may be empty) to its bars."""
    highest = max([b.interval[1] if b.interval else b.value for bars in groups.values() for b in bars]) or 1.0
    step = _step(highest)
    ticks = [step * n for n in range(math.ceil(round(highest / step, 6)) + 1)]

    def length(value: float) -> float:
        return value / ticks[-1] * PLOT

    marks: list[str] = []
    top = y = 72
    for heading, bars in groups.items():
        if heading:
            marks.append(f'<text x="16" y="{y + 14}" fill="{TEXT}" font-weight="600">{escape(heading)}</text>')
            y += 24
        for bar in bars:
            middle, width, end = y + BAR / 2, length(bar.value), LEFT + length(bar.value)
            marks.append(
                f'<text x="{LEFT - 10}" y="{middle + 4:g}" text-anchor="end" fill="{TEXT}">{escape(bar.side)}'
                f'<tspan fill="{QUIET}"> {escape(bar.note)}</tspan></text>'
            )
            if width:
                r = min(4, width)
                marks.append(
                    f'<path data-width="{width:.2f}" fill="{COLORS[bar.side]}" d="M{LEFT} {y}H{end - r:.2f}'
                    f'Q{end:.2f} {y} {end:.2f} {y + r:g}V{y + BAR - r:g}Q{end:.2f} {y + BAR} {end - r:.2f} {y + BAR}H{LEFT}Z"/>'
                )
            if bar.interval:
                low, high = (LEFT + length(limit) for limit in bar.interval)
                end = high
                marks.append(
                    f'<path fill="none" stroke="{TEXT}" stroke-width="1.5" d="M{low:.2f} {middle:g}H{high:.2f}'
                    f'M{low:.2f} {middle - 4:g}v8M{high:.2f} {middle - 4:g}v8"/>'
                )
            marks.append(
                f'<text x="{end + 8:.2f}" y="{middle + 4:g}" fill="{TEXT}" font-weight="600">{escape(text(bar.value))}</text>'
            )
            y += ROW
        y += 8
    bottom = y - 8
    grid = [
        f'<path stroke="{GRID}" d="M{LEFT + length(tick):.2f} {top - 6}V{bottom}"/>'
        f'<text x="{LEFT + length(tick):.2f}" y="{bottom + 16}" text-anchor="middle" fill="{QUIET}" font-size="11">'
        f"{escape(text(tick))}</text>"
        for tick in ticks
    ]
    height = bottom + 30
    return "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" width="{WIDTH}" height="{height}" '
        f'role="img" font-family="system-ui, Segoe UI, Arial, sans-serif" font-size="13">',
        f"<title>{escape(title)}</title>",
        f'<rect width="{WIDTH}" height="{height}" fill="{SURFACE}"/>',
        f'<text x="16" y="26" fill="{TEXT}" font-size="16" font-weight="600">{escape(title)}</text>',
        f'<text x="16" y="46" fill="{QUIET}" font-size="12">{escape(subtitle)}</text>',
        *grid,
        *marks,
        "</svg>",
        "",
    ])
