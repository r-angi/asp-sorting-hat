"""Draws colored tables to PNG files."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.colors import to_rgb

UNKNOWN_FILL = '#D3D3D3'
_LABEL_FILL = '#E9ECEF'
_TEXT_COLOR = '#1A1A1A'
_MUTED_COLOR = '#555555'
_DIVIDER_COLOR = '#9AA0A6'

# All sizes are in inches, so a row has the same height in every image.
_MARGIN = 0.35
_LINE_HEIGHT = 0.27
_BLOCK_GAP = 0.16
_TABLE_GAP = 0.45
_CELL_GAP = 0.03
_FONT_SIZE = 9.0
_CHAR_WIDTH_PER_POINT = 0.0088

_CENTER_COLORS: tuple[str, ...] = (
    '#0077BB',
    '#EE7733',
    '#228833',
    '#CCBB44',
    '#AA3377',
    '#66CCEE',
    '#EE6677',
    '#009988',
    '#332288',
    '#CC6677',
    '#44AA99',
    '#882255',
    '#117733',
    '#DDCC77',
    '#6699CC',
    '#AA4499',
    '#997700',
    '#661100',
)


@dataclass(frozen=True)
class Cell:
    """One colored cell. Extra ``lines`` stack inside it, each with its own fill."""

    lines: tuple[tuple[str, str | None], ...]
    bold: bool = False


@dataclass(frozen=True)
class Block:
    """Rows that belong together, with an optional label drawn beside them."""

    rows: list[list[Cell]]
    label: str = ''


@dataclass(frozen=True)
class Table:
    title: str
    columns: list[tuple[str, float]]
    blocks: list[Block]
    label_column: tuple[str, float] | None = None

    @property
    def width(self) -> float:
        label_width = self.label_column[1] if self.label_column else 0.0
        return label_width + sum(width for _, width in self.columns)

    @property
    def height(self) -> float:
        rows_height = sum(_row_height(row) for block in self.blocks for row in block.rows)
        return 2.4 * _LINE_HEIGHT + rows_height + _BLOCK_GAP * len(self.blocks)


def cell(text: object, fill: str | None = None, *, bold: bool = False) -> Cell:
    return Cell(lines=((f'{text}', fill),), bold=bold)


def center_colors(center_names: Sequence[str]) -> dict[str, str]:
    """Give each center the same color in every image."""
    return {name: _CENTER_COLORS[i % len(_CENTER_COLORS)] for i, name in enumerate(center_names)}


def render_tables(
    output_path: Path | str,
    title: str,
    notes: Sequence[str],
    tables: Sequence[Table],
    colors: Mapping[str, str],
) -> None:
    """Draw ``tables`` side by side under a title, notes and a center color key."""
    header_height = 0.5 + 0.24 * len(notes) + 0.45
    content_width = sum(table.width for table in tables) + _TABLE_GAP * (len(tables) - 1)
    note_width = max(_text_width(note, 10.0) for note in notes)
    fig_width = max(content_width, note_width) + 2 * _MARGIN
    fig_height = header_height + max(table.height for table in tables) + 2 * _MARGIN

    fig = plt.figure(figsize=(fig_width, fig_height), facecolor='white')
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.set_xlim(0, fig_width)
    ax.set_ylim(fig_height, 0)
    ax.axis('off')

    ax.text(_MARGIN, _MARGIN + 0.15, title, fontsize=17, fontweight='bold', color=_TEXT_COLOR, va='center')
    y = _MARGIN + 0.5
    for note in notes:
        ax.text(_MARGIN, y, note, fontsize=10, color=_MUTED_COLOR, va='center')
        y += 0.24
    _draw_color_key(ax, y + 0.08, colors)

    x = _MARGIN
    for table in tables:
        _draw_table(ax, x, _MARGIN + header_height, table)
        x += table.width + _TABLE_GAP

    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f'Saved {output_path}')


def _text_width(text: str, font_size: float) -> float:
    return len(text) * font_size * _CHAR_WIDTH_PER_POINT


def _row_height(row: list[Cell]) -> float:
    return _LINE_HEIGHT * max(len(item.lines) for item in row)


def _text_color(fill: str | None) -> str:
    """Pick dark or white text, whichever reads better on ``fill``."""
    if fill is None:
        return _TEXT_COLOR
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in to_rgb(fill)]
    luminance = 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]
    return _TEXT_COLOR if luminance > 0.25 else 'white'


def _draw_box(
    ax: Axes, x: float, y: float, width: float, height: float, text: str, fill: str | None, *, bold: bool = False
) -> None:
    """Draw one filled box and shrink its text to fit."""
    if fill is not None:
        box = plt.Rectangle((x, y), width - _CELL_GAP, height - _CELL_GAP, facecolor=fill, edgecolor='none')
        ax.add_patch(box)
    text_lines = text.split('\n')
    longest_line = max(text_lines, key=len)
    fit_width = (width - 0.1) / max(_text_width(longest_line, _FONT_SIZE), 0.01)
    fit_height = height / (0.18 * len(text_lines))
    ax.text(
        x + (width - _CELL_GAP) / 2,
        y + (height - _CELL_GAP) / 2,
        text,
        fontsize=_FONT_SIZE * min(1.0, fit_width, fit_height),
        fontweight='bold' if bold else 'normal',
        color=_text_color(fill),
        ha='center',
        va='center',
        parse_math=False,
    )


def _draw_color_key(ax: Axes, y: float, colors: Mapping[str, str]) -> None:
    x = _MARGIN
    for name, color in colors.items():
        width = _text_width(name, _FONT_SIZE) + 0.35
        _draw_box(ax, x, y, width, _LINE_HEIGHT, name, color, bold=True)
        x += width + 0.05


def _draw_table(ax: Axes, left: float, top: float, table: Table) -> None:
    ax.text(left, top + _LINE_HEIGHT / 2, table.title, fontsize=12, fontweight='bold', color=_TEXT_COLOR, va='center')
    y = top + 1.3 * _LINE_HEIGHT
    label_width = table.label_column[1] if table.label_column else 0.0

    headers = [table.label_column, *table.columns] if table.label_column else table.columns
    x = left
    for name, width in headers:
        _draw_box(ax, x, y, width, _LINE_HEIGHT, name, None, bold=True)
        x += width
    y += _LINE_HEIGHT

    for block in table.blocks:
        ax.plot([left, left + table.width], [y, y], color=_DIVIDER_COLOR, linewidth=1.0)
        y += _BLOCK_GAP / 2
        block_height = sum(_row_height(row) for row in block.rows)
        if table.label_column:
            _draw_box(ax, left, y, label_width, block_height, block.label, _LABEL_FILL, bold=True)
        for row in block.rows:
            row_height = _row_height(row)
            x = left + label_width
            for item, (_, width) in zip(row, table.columns, strict=True):
                line_height = row_height / len(item.lines)
                for i, (text, fill) in enumerate(item.lines):
                    _draw_box(ax, x, y + i * line_height, width, line_height, text, fill, bold=item.bold)
                x += width
            y += row_height
        y += _BLOCK_GAP / 2
