"""Build the eight DeepHaul figures and their source-value register."""
import json
import os
import re
import statistics
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
os.environ["MPLCONFIGDIR"] = str(ROOT / ".mpl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, PercentFormatter, StrMethodFormatter

DATA = json.loads(Path("charts_data.json").read_text())
OUT = Path("charts")
OUT.mkdir(exist_ok=True)
CODEX, FABLE, OPUS, BOT = (
    "Codex (GPT-6.2 Astra)", "Claude Fable 5.2", "Claude Opus 5.5", "Scripted bot"
)
SHORT = {CODEX: "Codex", FABLE: "Fable", OPUS: "Opus", BOT: "Scripted bot"}
GREY = "#8c8b86"
THEMES = {
    "light": ("#fcfcfb", "#0b0b0b", "#52514e", "#2a78d6", "#eb6834", "#1baf7a", "#eda100",
              "#6250d6", "#008300", "#e87ba4"),
    "dark": ("#1a1a19", "#f0efec", "#c3c2b7", "#3987e5", "#d95926", "#199e70", "#c98500",
             "#9085e9", "#0ca30c", "#d55181"),
}
LW = 2 * 72 / 200
MS = 4
register = {}
derived = {}
captions = {}


def path_of(parts):
    return "$" + "".join(f"[{json.dumps(p, ensure_ascii=False)}]" for p in parts)


def value(*parts):
    obj = DATA
    for part in parts:
        obj = obj[part]
    register[chart][path_of(parts)] = obj
    return obj


def setup(mode):
    global surface, ink, muted, colors, conditions
    surface, ink, muted, *slots = THEMES[mode]
    colors = dict(zip(SHORT, slots))
    conditions = dict(zip("CMTI", [GREY, *slots[4:]]))
    plt.rcParams.update({
        "figure.figsize": (8, 4.5), "figure.dpi": 200, "savefig.dpi": 200,
        "figure.facecolor": surface, "axes.facecolor": surface, "text.color": ink,
        "axes.labelcolor": muted, "xtick.color": muted, "ytick.color": ink,
        "font.family": "sans-serif", "font.size": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 8, "xtick.major.size": 0,
        "ytick.major.size": 0, "xtick.major.pad": 5, "ytick.major.pad": 6,
        "svg.fonttype": "none", "svg.hashsalt": "DeepHaul", "axes.axisbelow": True,
        **{f"axes.spines.{s}": False for s in ("top", "right", "bottom", "left")},
    })


def frame(title, subtitle, source):
    fig = plt.figure()
    fig.text(.047, .944, title, va="top", size=17, weight="bold")
    fig.text(.048, .854, subtitle, va="top", size=8.5, color=muted)
    fig.add_artist(Line2D([.048, .952], [.098, .098], transform=fig.transFigure,
                          color=muted, alpha=.28, linewidth=.45))
    fig.text(.048, .052, "DeepHaul benchmark  ·  " + source, va="center", size=7, color=muted)
    return fig


def grid(ax, axis="x"):
    ax.grid(axis=axis, color=muted, alpha=.17, lw=.45)


def dot(ax, x, y, c, marker="o", size=MS, hollow=False, **kw):
    ax.plot(x, y, ls="none", marker=marker, ms=size, mec=c,
            mfc=surface if hollow else c, mew=.8, clip_on=False, zorder=4, **kw)


def label(ax, x, y, msg, dx=5, dy=0, **kw):
    ax.annotate(msg, (x, y), xytext=(dx, dy), textcoords="offset points",
                va="center", annotation_clip=False, **kw)


def row_labels(ax, names):
    ax.set_yticks(range(len(names)), names)
    ax.set_ylim(len(names)-.5, -.5)


def leaderboard():
    group, two = "leaderboard_game1", "leaderboard_two_game"
    names = sorted(DATA[group], key=lambda n: DATA[group][n]["haul_ub"], reverse=True)
    n_maps = value(group, CODEX, "n")
    fig = frame("Fable and Codex lead the first game",
                "Mean Haul ÷ UB by player. Whiskers show one standard error.",
                f"{n_maps} maps  ·  Bars show game one. Open diamonds show the two-game mean.")
    ax = fig.add_axes([.245, .235, .70, .51])
    row_labels(ax, names)
    for y, n in enumerate(names):
        mean, se, arrived, total = [value(group, n, k) for k in ("haul_ub","se","arrived","n")]
        ax.barh(y, mean, height=.24, color=colors[n])
        ax.errorbar(mean, y, xerr=se, fmt="none", ecolor=ink, elinewidth=.62, capsize=2)
        label(ax, mean+se, y, f"{arrived}/{total} arrived", size=7.6)
        match = next((k for k in DATA[two] if k.startswith(n)), None)
        if match:
            avg = value(two, match, "haul_ub")
            dot(ax, avg, y+.26, colors[n], "D", 3.4, hollow=True)
            if "incomplete" in match:
                count = value(two, match, "seeds_with_two_games")
                label(ax, avg, y+.26, f"{count} of {total} maps so far", size=6.8, color=muted)
    ax.set(xlim=(0,.51), xlabel="Haul ÷ UB")
    grid(ax)
    captions[chart] = "Fable and Codex earn about a third of the per-map upper bound in game one, ahead of the scripted bot and Opus."
    return fig


def other_models():
    group, ref = "other_models_game1", "leaderboard_game1"
    goal = value(ref, CODEX, "n")
    fig = frame("Sol reaches the depot almost as often as Codex",
                "Game-one arrivals, with mean Haul ÷ UB beside each bar.",
                f"{goal} maps planned per model")
    ax = fig.add_axes([.34,.205,.58,.578])
    names = [CODEX, *sorted(DATA[group], key=lambda n: DATA[group][n]["arrived"], reverse=True)]
    display = []
    for y, n in enumerate(names):
        base = ref if n == CODEX else group
        count, mean, total = [value(base, n, k) for k in ("arrived","haul_ub","n")]
        name = n
        if n == CODEX:
            name = "Codex (reference)"
        if n.startswith("MiniMax"):
            name = f"MiniMax M3 ({total} of {goal} games)"
        display.append(name)
        color = colors.get(n, GREY)
        ax.barh(y, count, height=.44, color=color)
        if not count:
            dot(ax,count,y,color,"|",3.2)
        label(ax,count,y,f"{count}  ·  {mean:.3g}",size=7)
    row_labels(ax,display)
    ax.tick_params(axis="y",labelsize=7.2)
    ax.set(xlim=(0,goal*1.28),xticks=np.linspace(0,goal,5),xlabel="Depot arrivals")
    grid(ax)
    captions[chart] = "Sol comes within one arrival of Codex, but its mean Haul ÷ UB is much lower."
    return fig


def effort():
    g = "effort"
    n_maps = value(g,"codex_two_game","high","seeds_with_two_games")
    fig = frame("Codex gains the most from extra effort",
                "Mean Haul ÷ UB at each effort setting, on a shared scale.",
                f"{n_maps} maps  ·  Two games for Codex and game one for Luna and Haiku  ·  Mean ± standard error")
    first = None
    for j,(arm,name) in enumerate([("codex_two_game","Codex"),("luna_game1","Luna"),("haiku_game1","Haiku")]):
        ax = fig.add_axes([.094+j*.303,.235,.259,.465],sharey=first)
        if first is None:
            first = ax
        levels = ["low","medium","high","xhigh"]
        means = [value(g,arm,l,"haul_ub") for l in levels]
        errors = [value(g,arm,l,"se") for l in levels]
        color = colors[CODEX] if j==0 else GREY
        ax.errorbar(range(len(levels)),means,yerr=errors,color=color,lw=LW,
                    marker="o",ms=MS,elinewidth=.55,capsize=2,clip_on=False)
        ax.set(ylim=(0,.5),xlim=(-.35,3.35),xticks=range(len(levels)),xticklabels=levels)
        ax.set_yticks(np.linspace(0,.5,6))
        ax.tick_params(axis="x",labelsize=7)
        ax.tick_params(axis="y",labelleft=j==0)
        ax.set_title(name,loc="left",size=10,weight="bold",pad=7)
        label(ax,3,means[-1],name,-2,25 if j==0 else (20 if j==2 else 12),
              ha="right",size=7.4)
        grid(ax,"y")
    captions[chart] = "Codex’s mean Haul ÷ UB rises at every effort setting, while Luna stays near zero and Haiku makes smaller gains."
    return fig


def full_clock_note():
    g = "full_clock_note"
    n_maps = value(g,"Opus, no note (game 1)","n")
    fig = frame("Both players earn more with the full-clock note",
                "Mean Haul ÷ UB with and without the note, compared within each player.",
                f"{n_maps} maps  ·  Game one for Opus and two games for Codex")
    ax = fig.add_axes([.20,.235,.71,.50])
    names = [OPUS,CODEX]
    row_labels(ax,["Opus\nGame one","Codex\nTwo games"])
    for y,n in enumerate(names):
        keys = [next(k for k in DATA[g] if k.startswith(SHORT[n]+", "+condition)) for condition in ["no note","with note"]]
        vals = [value(g,k,"haul_ub") for k in keys]
        ax.plot(vals,[y,y],color=colors[n],lw=LW)
        for j,(x,tag) in enumerate(zip(vals,["Without note","With note"])):
            dot(ax,x,y,colors[n],size=5.5,hollow=j==0)
            label(ax,x,y,f"{tag}\n{x:.3f}",0,17 if j==1 else -17,
                  ha="center",size=7.6,linespacing=1.3)
    ax.set(xlim=(0,.50),xlabel="Haul ÷ UB")
    grid(ax)
    captions[chart] = "The full-clock note raises mean Haul ÷ UB for both Opus in game one and Codex across two games."
    return fig


def clock_left():
    note = value("note")
    ticks = int(re.search(r"clock_left = \((\d+)",note)[1])
    fig = frame("The scripted bot uses more of the clock",
                f"Share of {ticks:,} ticks unused at depot arrival. Each dot is one completed game.",
                "Both games for Codex and game one for the other players  ·  Diamonds mark medians.")
    ax = fig.add_axes([.244,.225,.682,.52])
    names = list(SHORT)
    row_labels(ax,names)
    for y,n in enumerate(names):
        base = "leaderboard_two_game" if n==CODEX else "leaderboard_game1"
        path = (base,n,"clock_left")
        vals = [value(*path,i) for i in range(len(DATA[base][n]["clock_left"]))]
        # Stack nearby dots on separate lanes without shifting their time coordinates.
        lanes = []
        for x in sorted(vals):
            lane = next((i for i,last in enumerate(lanes) if x-last>.010),len(lanes))
            if lane==len(lanes):
                lanes.append(x)
            else:
                lanes[lane]=x
            dot(ax,x,y+.105-lane*.108,colors[n],size=3.6)
        median = statistics.median(vals)
        derived[chart][f"Median of {path_of(path)}"] = median
        dot(ax,median,y+.30,colors[n],"D",4.2,hollow=True)
        label(ax,median,y+.30,f"{median:.1%}",6,0,size=7.4)
    ax.set(xlim=(0,1),xlabel="Share of clock remaining")
    ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    grid(ax)
    captions[chart] = "At the median arrival, the scripted bot has about 5% of its ticks left, compared with 35–46% for the three models."
    return fig


def replay_exam():
    g = "replay_exam"
    note = value("replay_exam_note")
    credits,extra,back = re.findall(r"[\d,]+(?= credits| ticks)",note)
    models = list(DATA[g])
    fig = frame("Extra credits make shield buying more likely",
                f"C = unchanged    M = +{credits} credits    T = +{extra} ticks    I = +{back} ticks",
                "Replay exam  ·  Rates are shares of repeated answers in each condition.")
    for j,(section,heading) in enumerate([("S1","S1   Plan to buy a shield"),("S2","S2   Plan to return to base")]):
        ax = fig.add_axes([.242+j*.397,.220,.30,.49])
        row_labels(ax,models if not j else [""]*len(models))
        ax.set_title(heading,loc="left",size=9,weight="bold",pad=10)
        for y,n in enumerate(models):
            rates = DATA[g][n][section]["rate"]
            for off,c in zip(np.linspace(-.25,.25,len(rates)),rates):
                x = value(g,n,section,"rate",c)
                color = conditions[c]
                ax.hlines(y+off,0,x,colors=color,linewidth=LW)
                dot(ax,x,y+off,color,{"C":"o","M":"s","T":"^","I":"D"}[c],3.5)
                label(ax,x,y+off,c,4,0,size=6.4)
        ax.set(xlim=(-.03,1.05),xticks=[0,.5,1])
        ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        grid(ax)
        if j and all(v[section]["rate"][c]==0 for v in DATA[g].values() for c in v[section]["rate"]):
            ax.text(.34,.49,f"{x:.0%} in every\ncondition",transform=ax.transAxes,
                    size=11,weight="bold",linespacing=1.3,
                    bbox=dict(facecolor=surface,edgecolor="none",pad=3))
    captions[chart] = "Extra credits raise planned shield purchases in every arm, while every final-departure replay yields a zero return-to-base rate."
    return fig


def probes():
    g = "probes"
    fig = frame("Every model beats both hazard baselines",
                "Brier score for hazard forecasts. Lower scores mean better forecasts.",
                "Both games for Codex and Opus  ·  Fable’s game-one result is exploratory.")
    ax = fig.add_axes([.255,.215,.67,.56])
    arms = list(DATA[g])
    row_labels(ax,[a.split(" (both games)")[0].replace(", both games","").split(" (game 1")[0] for a in arms])
    for y,arm in enumerate(arms):
        n = next(n for n in SHORT if SHORT[n] in arm)
        model,baseline,zero = [value(g,arm,k) for k in ("brier","base_brier","zero")]
        ax.hlines(y,min(model,baseline,zero),max(model,baseline,zero),colors=muted,alpha=.32,lw=.5)
        dot(ax,model,y,colors[n],size=4.4)
        dot(ax,baseline,y,GREY,"s",4.2,hollow=True)
        dot(ax,zero,y,GREY,"|",6)
        label(ax,baseline,y,"Rules",0,7,ha="center",size=6.6,color=muted)
        label(ax,zero,y,"Always zero",0,-7,ha="center",size=6.6,color=muted)
    ax.set(xlim=(0,.21),xlabel="Brier score")
    ax.xaxis.set_major_locator(MultipleLocator(.05))
    grid(ax)
    captions[chart] = "All five probe arms produce lower Brier scores than both the published hazard-rate forecast and the always-zero forecast."
    return fig


def timeline_map9():
    g = "timeline_map9_game1"
    limit = int(re.search(r"clock_left = \((\d+)",value("note"))[1])
    fig = frame("Opus arrives first, but Codex brings back the most",
                "Depth at each logged event on map 9. End labels give each player’s final Haul in credits.",
                "Map 9  ·  Game one  ·  Lines connect successive logged events.")
    ax = fig.add_axes([.105,.285,.826,.402])
    bottom = max(e["depth"] for record in DATA[g].values() for e in record["events"])
    ax.set(xlim=(0,limit),ylim=(bottom,0),ylabel="Depth (rows)")
    ax.set_yticks([0,40,80,bottom])
    ax.set_xticks(np.linspace(0,limit,7))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.xaxis.tick_top()
    ax.tick_params(axis="x",pad=5)
    ax.text(0,1.18,"Game tick",transform=ax.transAxes,ha="left",size=7.4,color=muted)
    ax.axvline(limit,ls="--",lw=.75,color=muted,clip_on=False)
    ax.text(1,1.18,"time limit",transform=ax.transAxes,ha="right",size=7.4,color=muted)
    grid(ax,"both")
    for n,record in DATA[g].items():
        path = (g,n,"events")
        ticks,depths,kinds = zip(*[(value(*path,i,"tick"),value(*path,i,"depth"),value(*path,i,"kind"))
                                   for i in range(len(record["events"]))])
        ax.plot(ticks,depths,color=colors[n],lw=LW,clip_on=False)
        for kind,marker,size in [("trade","s",3.1),("recall","^",5.2)]:
            pairs = [(t,d) for t,d,k in zip(ticks,depths,kinds) if k==kind]
            if pairs:
                x,y = zip(*pairs)
                dot(ax,x,y,colors[n],marker,size,hollow=kind=="trade")
        if value(g,n,"outcome")=="arrived":
            dot(ax,ticks[-1],depths[-1],colors[n],"D",4.4)
        haul = value(g,n,"haul")
        dx,dy,align = {OPUS:(-12,-10,"right"),FABLE:(-6,-31,"right"),
                       CODEX:(10,-10,"left"),BOT:(0,-22,"right")}[n]
        ax.annotate(f"{SHORT[n]}\n{haul:,}",(ticks[-1],depths[-1]),xytext=(dx,dy),
                    textcoords="offset points",ha=align,va="top",size=7.3,
                    arrowprops=dict(arrowstyle="-",color=colors[n],lw=.65,shrinkA=1,shrinkB=3))
    for x,mark,title in [(.29,"s","Base trade"),(.457,"^","Recall"),(.58,"D","Arrival")]:
        fig.add_artist(Line2D([x],[.777],transform=fig.transFigure,marker=mark,ms=4,
                              ls="",mec=muted,mfc=surface if mark=="s" else muted))
        fig.text(x+.012,.777,title,size=7,va="center",color=muted)
    captions[chart] = "On map 9, Opus reaches the depot first, Codex earns the most credits, and the scripted bot arrives closest to the time limit."
    return fig


def write_numbers():
    lines = ["# DeepHaul chart values", "",
             "Paths use zero-based array indices in `charts_data.json`. Values retain their JSON precision. "
             "Percentage labels multiply the recorded fraction by 100. Medians use the listed observations, "
             "averaging the two middle observations for an even sample.", ""]
    for name, rows in register.items():
        lines += [f"## {name}", "", "| JSON path | Value |", "|---|---|"]
        for path, val in rows.items():
            lines.append(f"| `{path}` | {val} |")
        if derived[name]:
            lines += ["", "| Calculation and input path | Plotted value |", "|---|---|"]
            lines.extend(f"| {desc} | {result} |" for desc,result in derived[name].items())
        lines.append("")
    Path("NUMBERS.md").write_text("\n".join(lines))


def palette_report(mode, palette):
    args = ["node","validate_palette.js",",".join(palette),"--mode",mode]
    result = subprocess.run(args,capture_output=True,text=True)
    failures = [l.strip() for l in result.stdout.splitlines() if "[FAIL]" in l]
    # The required unchanged condition is intentionally achromatic.
    if result.returncode and not (result.returncode==1 and len(failures)==1 and
                                  "Chroma floor" in failures[0] and GREY in failures[0]):
        raise RuntimeError(result.stdout + result.stderr)
    return f"`{' '.join(args)}`\n\n```text\n{result.stdout.strip()}\n```\n"


def write_readme():
    lines = ["# DeepHaul figures", "",
             "Build the SVGs, 1600 × 900 PNGs and value register from this folder with", "",
             "```sh", "MPLCONFIGDIR=./.mpl python make_charts.py",
             "```", "", "## Captions", ""]
    for name, caption in captions.items():
        lines.append(f"- **{name}** — {caption}")
    lines += ["", "## Reading the data", "",
              "- Only S2 is uniformly zero. "
              "S1 shield-buying rates with extra credits range from 84.8% to 94.9%.",
              "- Fable’s two-game mean covers nine paired maps. Its game-one bar covers all sixteen.",
              "- MiniMax stopped after four games. Four other models recorded zero arrivals in complete sets of sixteen. "
              "Five of twelve comparison models recorded zero arrivals, so the title focuses on Sol’s near-complete arrival record.",
              "- Clock observations include arrived games only. The median weights each observed arrival equally.",
              "- Timeline segments join logged positions. A cluster of trades at the base can represent several actions in one visit. "
              "Diamonds identify the final logged event of an arrived run.", "",
              "## Replay condition colours", "",
              "C uses the specified neutral grey, M uses violet, T uses green and I uses magenta. "
              "Each point also carries its condition letter and shape. The full-palette check flags the mandated grey "
              "because its chroma is below the categorical floor. The three additional colours pass together in both modes.", ""]
    if not Path("validate_palette.js").exists():
        # The palette checker is not part of this repository: keep the recorded check output.
        old = Path("README.md").read_text()
        head = "\n".join(lines[:lines.index("## Replay condition colours")]) + "\n"
        Path("README.md").write_text(head + old[old.index("## Replay condition colours"):])
        return
    for mode in THEMES:
        setup(mode)
        lines += [f"### {mode.capitalize()}","","Full condition set","",
                  palette_report(mode,conditions.values()),"Additional colours","",
                  palette_report(mode,[conditions[c] for c in "MTI"])]
    Path("README.md").write_text("\n".join(lines))


if __name__=="__main__":
    for draw in [leaderboard,other_models,effort,full_clock_note,clock_left,replay_exam,probes,timeline_map9]:
        chart = draw.__name__
        register[chart], derived[chart] = {}, {}
        for mode in THEMES:
            setup(mode)
            fig = draw()
            for ext in ["svg","png"]:
                fig.savefig(OUT / f"{chart}_{mode}.{ext}",
                            metadata={"Date":None} if ext=="svg" else {})
            plt.close(fig)
    write_numbers()
    write_readme()
