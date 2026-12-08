"""Draw the Round 2 leaderboard chart shown in the README, from results/published_table.json.

    pip install -e ".[charts]"
    MPLCONFIGDIR=./.mpl python results/charts/make_readme_chart.py

Writes charts/readme_leaderboard_{light,dark}.{png,svg} next to this file. One bar per setup (the README table's
rows): mean Haul / UB_market over the 16 Round 2 maps, with one standard error either side. Colours follow the
model, with one colour per model type as on the website, so a model keeps its colour in every setup.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
TABLE = HERE.parent / "published_table.json"
OUT = HERE / "charts"

# surface, ink, muted text, grid
THEMES = {"light": ("#fcfcfb", "#0b0b0b", "#52514e", "#d9d8d3"),
          "dark": ("#1a1a19", "#f0efec", "#c3c2b7", "#3a3936")}

# Model type -> colour (the website's code) and legend text, in legend order.
TYPES = [
    ("fable", "#ae5528", "Claude Fable"),
    ("claude", "#c3972a", "Claude Opus, Sonnet"),
    ("astra62", "#30b4ad", "GPT-6.2 Astra"),
    ("gpt", "#3a75af", "GPT-6.2 Sol, GPT-6 Astra"),
    ("open", "#b57bdd", "Open-weight (DeepSeek, GLM) via Perplexity"),
    ("bot", "#aaa59c", "Scripted bot"),
]
COLOR = {k: c for k, c, _ in TYPES}
MODEL_TYPE = {"claude-fable-5-2": "fable", "claude-opus-5-5": "claude", "claude-sonnet-5-5": "claude",
              "gpt-6.2-astra": "astra62", "gpt-6.2-sol": "gpt", "gpt-6-astra": "gpt",
              "perplexity/deepseek-v4.1-flash": "open", "perplexity/glm-5.3-flash": "open"}
NAMES = {"perplexity/deepseek-v4.1-flash": "DeepSeek V4.1 Flash", "perplexity/glm-5.3-flash": "GLM 5.3 Flash"}


def rows():
    d = json.loads(TABLE.read_text())
    out = []
    for s in d["setups"]:
        if s["round"] != "R2":
            continue
        model = s["model"]
        name = NAMES.get(model, s["display_name"].split(" · ")[0])
        parts = [name, s["think"]] + ([s["hint"]] if s.get("hint") else [])
        out.append((" · ".join(parts), MODEL_TYPE[model], s["haul_over_ub"]["mean"], s["haul_over_ub"]["se"]))
    bot = d["bots"]["R2"]["haul_over_ub"]
    out.append(("Scripted bot", "bot", bot["mean"], bot["se"]))
    return sorted(out, key=lambda r: -r[2])


def draw(mode, data):
    surface, ink, muted, gridc = THEMES[mode]
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 10, "svg.fonttype": "none", "svg.hashsalt": "DeepHaul",
        "figure.facecolor": surface, "axes.facecolor": surface, "text.color": ink, "axes.labelcolor": muted,
        "xtick.color": muted, "ytick.color": ink, "xtick.major.size": 0, "ytick.major.size": 0,
        "axes.axisbelow": True, **{f"axes.spines.{s}": False for s in ("top", "right", "bottom", "left")},
    })
    n = len(data)
    fig = plt.figure(figsize=(12, 0.36 * n + 2.6), dpi=150)
    top_in, bottom_in = 1.6, 0.95
    h = fig.get_figheight()
    ax = fig.add_axes([0.30, bottom_in / h, 0.66, 1 - (top_in + bottom_in) / h])
    fig.text(0.02, 1 - 0.22 / h, "Round 2 leaderboard", va="top", size=17, weight="bold")
    fig.text(0.02, 1 - 0.62 / h, "Mean Haul ÷ UB_market over the 16 Round 2 maps, one bar per setup. Whiskers show "
             "one standard error. 1.0 is not reachable.", va="top", size=10, color=muted)
    handles = [Patch(facecolor=c, edgecolor="none", label=t) for _, c, t in TYPES]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.015, 1 - 0.95 / h), ncol=3, frameon=False,
               fontsize=9.5, handlelength=1.1, handleheight=0.9, columnspacing=1.6, labelcolor=ink)
    y = list(range(n))[::-1]
    for yi, (label, kind, mean, se) in zip(y, data):
        ax.barh(yi, mean, height=0.62, color=COLOR[kind], edgecolor=surface, linewidth=1)
        ax.errorbar(mean, yi, xerr=se, fmt="none", ecolor=ink, elinewidth=0.9, capsize=2.5, capthick=0.9)
    ax.set_yticks(y, [r[0] for r in data], fontsize=10)
    ax.set_ylim(-0.6, n - 0.4)
    xmax = max(m + s for _, _, m, s in data)
    ax.set_xlim(0, round(xmax + 0.05, 1))
    ax.grid(axis="x", color=gridc, linewidth=0.7)
    ax.set_xlabel("Haul ÷ UB_market", fontsize=10)
    fig.add_artist(Line2D([0.02, 0.98], [0.42 / h, 0.42 / h], transform=fig.transFigure, color=muted, alpha=0.3,
                          linewidth=0.6))
    fig.text(0.02, 0.2 / h, "DeepHaul  ·  data: results/published_table.json  ·  drawn by "
             "results/charts/make_readme_chart.py", va="center", size=8.5, color=muted)
    OUT.mkdir(exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"readme_leaderboard_{mode}.{ext}", facecolor=surface,
                    metadata={"Date": None} if ext == "svg" else {"Software": None})
    plt.close(fig)


if __name__ == "__main__":
    data = rows()
    for mode in THEMES:
        draw(mode, data)
    print(f"{len(data)} rows -> {OUT}/readme_leaderboard_{{light,dark}}.{{png,svg}}")
