"""
viz_style.py - one look for every figure in this repo.

Usage (first cell of every notebook):
    from viz_style import set_style, PALETTE, show_table
    set_style()

What it does:
  - Latin Modern (the LaTeX / R Markdown serif) as the font, readable sizes
  - one fixed, colorblind-checked categorical palette (always the same order)
  - black outlines on bars, histograms, boxes and scatter points
  - light, recessive grid so the data stands out
"""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

# Categorical colours, always used in this order (blue, orange, aqua, yellow, pink, green, violet, red)
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600",
           "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]

BLUE, ORANGE, AQUA, YELLOW, PINK, GREEN, VIOLET, RED = PALETTE
GREY = "#8c8c8c"
EDGE = "black"

# Sequential (one hue, light -> dark) and diverging (blue <- grey -> orange) colour maps
SEQUENTIAL = LinearSegmentedColormap.from_list("seq_blue", ["#eef5fe", "#84b9f3", "#257de0", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list("div_blue_orange", ["#0f4a96", "#84b9f3", "#ececec", "#f6a77f", "#a8410e"])
mpl.colormaps.register(SEQUENTIAL, force=True)
mpl.colormaps.register(DIVERGING, force=True)

FONT_DIR = Path(__file__).resolve().parent / "fonts"
# fonts tried in order; to use another font, put its name first (e.g. "Palatino Linotype" or "Arial")
FONT_PREFERENCE = ["Latin Modern Roman", "LM Roman 10", "CMU Serif"]


def _register_fonts():
    """Load the bundled Latin Modern fonts; fall back to matplotlib's Computer Modern."""
    if FONT_DIR.exists():
        for font_file in FONT_DIR.glob("*.otf"):
            font_manager.fontManager.addfont(str(font_file))
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in FONT_PREFERENCE:
        if name in available:
            return name
    return "DejaVu Serif"


def set_style(font_scale=1.0):
    """Apply the shared theme. Call once at the top of a notebook."""
    font_name = _register_fonts()

    sns.set_theme(style="whitegrid", palette=PALETTE, font_scale=font_scale)
    mpl.rcParams.update({
        # typography
        "font.family": "serif",
        "font.serif": [font_name, "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "axes.unicode_minus": True,
        "font.size": 13 * font_scale,
        "axes.titlesize": 15 * font_scale,
        "axes.titleweight": "bold",
        "axes.labelsize": 13.5 * font_scale,
        "xtick.labelsize": 12 * font_scale,
        "ytick.labelsize": 12 * font_scale,
        "legend.fontsize": 11.5 * font_scale,
        "legend.title_fontsize": 12 * font_scale,
        "figure.titlesize": 17 * font_scale,
        "figure.titleweight": "bold",
        # black outlines on filled marks (bars, histograms, boxes, violins, scatter)
        "patch.force_edgecolor": True,
        "patch.edgecolor": EDGE,
        "patch.linewidth": 1.0,
        "scatter.edgecolors": EDGE,
        "lines.markeredgecolor": EDGE,
        "lines.markeredgewidth": 0.8,
        "lines.linewidth": 2.0,
        "boxplot.boxprops.color": EDGE,
        "boxplot.whiskerprops.color": EDGE,
        "boxplot.capprops.color": EDGE,
        "boxplot.medianprops.color": EDGE,
        # axes and grid: present but quiet
        "axes.edgecolor": "#333333",
        "axes.linewidth": 1.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": "#e3e3e3",
        "grid.linewidth": 0.8,
        "legend.frameon": True,
        "legend.edgecolor": "#cccccc",
        "legend.framealpha": 0.95,
        # output
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "figure.autolayout": False,
        "image.cmap": "seq_blue",
    })
    _patch_seaborn_defaults()
    pd.set_option("display.precision", 3)
    pd.set_option("display.max_columns", 40)


_SEABORN_DEFAULTS = {
    # full colour + black edges on filled marks
    "barplot": dict(saturation=1, edgecolor=EDGE, linewidth=1),
    "countplot": dict(saturation=1, edgecolor=EDGE, linewidth=1),
    "boxplot": dict(saturation=1, linecolor=EDGE, linewidth=1),
    "violinplot": dict(saturation=1, linecolor=EDGE, linewidth=1),
    "boxenplot": dict(saturation=1, linecolor=EDGE, linewidth=1),
    "histplot": dict(edgecolor=EDGE, linewidth=0.8),
    "scatterplot": dict(edgecolor=EDGE, linewidth=0.5),
    "stripplot": dict(edgecolor=EDGE, linewidth=0.5),
    "swarmplot": dict(edgecolor=EDGE, linewidth=0.5),
}


def _patch_seaborn_defaults():
    """Give seaborn's plotting functions our defaults (any explicit argument still wins)."""
    import functools
    for name, defaults in _SEABORN_DEFAULTS.items():
        original = getattr(sns, name)
        original = getattr(original, "_original", original)

        @functools.wraps(original)
        def wrapper(*args, _original=original, _defaults=defaults, **kwargs):
            for key, value in _defaults.items():
                kwargs.setdefault(key, value)
            return _original(*args, **kwargs)

        wrapper._original = original
        setattr(sns, name, wrapper)


def outline_bars(ax, linewidth=1.0):
    """Force a black edge on every bar/patch of an axes (useful after pandas .plot())."""
    for patch in ax.patches:
        patch.set_edgecolor(EDGE)
        patch.set_linewidth(linewidth)
    return ax


def label_bars(ax, fmt="{:.0f}", fontsize=10.5, padding=2):
    """Write the value on top of every bar."""
    for container in ax.containers:
        ax.bar_label(container, fmt=fmt, fontsize=fontsize, padding=padding)
    return ax


def show_table(data, caption=None, precision=3, index=True):
    """Display a table nicely: convert to DataFrame, round and display()."""
    from IPython.display import display, Markdown

    table = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
    if caption:
        display(Markdown(f"**{caption}**"))
    table = table.round(precision)
    numeric = table.select_dtypes("float").columns
    table[numeric] = table[numeric] + 0.0                     # turns -0.0 into 0.0
    if not index:
        table = table.reset_index(drop=True)
    display(table)
