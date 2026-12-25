import argparse
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


# Second training seed (s777) checkpoints recorded in
# docs/fact_sheets/fact_sheet_phase3_val.md (lines 105-106).
S777_STEPS = [1200, 1600]
S777_DATA = {
    "solv_boxerr": [73.17, 79.68],
    "solv_cer": [0.5450, 0.6328],
    "solv_disag": [39.65, 39.19],
    "lpips": [0.4240, 0.4663],
}

RUNS = [
    (
        "lora2_t499_s231",
        {
            "label": "LoRA 2",
            "color": "tab:blue",
            "linestyle": "-",
            "marker": "o",
            "markersize": 4.5,
            "linewidth": 1.5,
        },
    ),
    (
        "lora3_t499_w15_s231",
        {
            "label": "LoRA 3 (weighted)",
            "color": "tab:orange",
            "linestyle": "-",
            "marker": "s",
            "markersize": 4.5,
            "linewidth": 1.5,
        },
    ),
    (
        "lora3_maskonly_s231",
        {
            "label": "LoRA 3 (mask-only, s231)",
            "color": "tab:green",
            "linestyle": "-",
            "marker": "^",
            "markersize": 5.0,
            "linewidth": 1.6,
        },
    ),
]

S777_STYLE = {
    "label": "LoRA 3 (mask-only, s777)",
    "color": "tab:red",
    "linestyle": "--",
    "marker": "d",
    "markersize": 4.8,
    "linewidth": 1.4,
}

BASE_STYLE = {
    "label": "Base DoSSR",
    "color": "black",
    "linestyle": "--",
    "linewidth": 1.1,
}

BICUBIC_STYLE = {
    "label": "Bicubic ×4",
    "color": "gray",
    "linestyle": ":",
    "linewidth": 1.2,
}

PANELS = [
    {
        "key": "solv_boxerr",
        "title": "(a) HR-Solvable Box Error Rate",
        "ylabel": "Box Error (%)",
        "ylim": (52, 86),
        "yticks": [55, 60, 65, 70, 75, 80, 85],
        "include_bicubic": True,
    },
    {
        "key": "solv_cer",
        "title": "(b) HR-Solvable Mean CER",
        "ylabel": "CER",
        "ylim": (0.40, 0.66),
        "yticks": [0.40, 0.45, 0.50, 0.55, 0.60, 0.65],
        "include_bicubic": True,
    },
    {
        "key": "solv_disag",
        "title": "(c) Cross-Seed OCR Disagreement",
        "ylabel": "Disagreement (%)",
        "ylim": (30, 55),
        "yticks": [30, 35, 40, 45, 50, 55],
        "include_bicubic": False,
    },
    {
        "key": "lpips",
        "title": "(d) Whole-Patch LPIPS",
        "ylabel": "LPIPS",
        "ylim": (0.38, 0.50),
        "yticks": [0.38, 0.40, 0.42, 0.44, 0.46, 0.48, 0.50],
        "include_bicubic": False,
    },
]


def configure_rcparams(base_fontsize: float) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "font.size": base_fontsize,
            "axes.titlesize": base_fontsize + 0.8,
            "axes.titleweight": "normal",
            "axes.labelsize": base_fontsize,
            "xtick.labelsize": base_fontsize - 0.8,
            "ytick.labelsize": base_fontsize - 0.8,
            "legend.fontsize": base_fontsize - 0.6,
            "axes.edgecolor": "black",
            "axes.linewidth": 0.8,
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def build_legend_handles(include_bicubic: bool) -> list[Line2D]:
    handles = [
        Line2D(
            [0],
            [0],
            color=spec["color"],
            linestyle=spec["linestyle"],
            linewidth=spec["linewidth"],
            marker=spec["marker"],
            markersize=spec["markersize"],
            label=spec["label"],
        )
        for _, spec in RUNS
    ]
    handles.append(
        Line2D(
            [0],
            [0],
            color=S777_STYLE["color"],
            linestyle=S777_STYLE["linestyle"],
            linewidth=S777_STYLE["linewidth"],
            marker=S777_STYLE["marker"],
            markersize=S777_STYLE["markersize"],
            label=S777_STYLE["label"],
        )
    )
    handles.append(
        Line2D(
            [0],
            [0],
            color=BASE_STYLE["color"],
            linestyle=BASE_STYLE["linestyle"],
            linewidth=BASE_STYLE["linewidth"],
            label=BASE_STYLE["label"],
        )
    )
    if include_bicubic:
        handles.append(
            Line2D(
                [0],
                [0],
                color=BICUBIC_STYLE["color"],
                linestyle=BICUBIC_STYLE["linestyle"],
                linewidth=BICUBIC_STYLE["linewidth"],
                label=BICUBIC_STYLE["label"],
            )
        )
    return handles


def draw_panel(ax, panel: dict, data: dict, steps: list[int], show_xlabel: bool) -> None:
    key = panel["key"]
    base_val = data["references"]["Base DoSSR"][key]
    bic_val = data["references"]["Bicubic x4"][key]

    ax.axhline(
        base_val,
        color=BASE_STYLE["color"],
        linestyle=BASE_STYLE["linestyle"],
        linewidth=BASE_STYLE["linewidth"],
        zorder=1,
    )
    if panel["include_bicubic"] and bic_val is not None:
        if panel["ylim"][0] <= bic_val <= panel["ylim"][1]:
            ax.axhline(
                bic_val,
                color=BICUBIC_STYLE["color"],
                linestyle=BICUBIC_STYLE["linestyle"],
                linewidth=BICUBIC_STYLE["linewidth"],
                zorder=1,
            )

    for run_id, spec in RUNS:
        ys = [base_val] + data["runs"][run_id][key]
        ax.plot(
            steps,
            ys,
            color=spec["color"],
            linestyle=spec["linestyle"],
            linewidth=spec["linewidth"],
            marker=spec["marker"],
            markersize=spec["markersize"],
            zorder=3,
        )

    ax.plot(
        S777_STEPS,
        S777_DATA[key],
        color=S777_STYLE["color"],
        linestyle=S777_STYLE["linestyle"],
        linewidth=S777_STYLE["linewidth"],
        marker=S777_STYLE["marker"],
        markersize=S777_STYLE["markersize"],
        zorder=4,
    )

    ax.set_title(panel["title"], fontweight="normal", pad=6)
    ax.set_ylabel(panel["ylabel"])
    if show_xlabel:
        ax.set_xlabel("Training step")
    ax.set_xticks(steps)
    ax.set_xlim(-80, 2080)
    ax.set_ylim(*panel["ylim"])
    ax.set_yticks(panel["yticks"])

    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color("black")
        ax.spines[side].set_linewidth(0.8)

    ax.tick_params(direction="out", length=3.5, width=0.8, colors="black")
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.45, color="lightgray")
    ax.set_axisbelow(True)


def add_top_legend(fig, include_bicubic: bool, y_anchor: float = 0.985) -> None:
    handles = build_legend_handles(include_bicubic=include_bicubic)
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, y_anchor),
        ncol=3,
        frameon=True,
        fancybox=True,
        edgecolor="lightgray",
        facecolor="white",
        framealpha=0.95,
        borderpad=0.45,
        columnspacing=1.3,
        handlelength=2.2,
    )


def plot_unified_2x2(data: dict, out_path: Path) -> None:
    configure_rcparams(base_fontsize=9.2)
    steps = [0] + data["steps"]
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.2))
    for idx, (ax, panel) in enumerate(zip(axes.flat, PANELS)):
        draw_panel(ax, panel, data, steps, show_xlabel=(idx >= 2))
    add_top_legend(fig, include_bicubic=True, y_anchor=0.982)
    fig.subplots_adjust(
        left=0.09, right=0.98, bottom=0.10, top=0.83, wspace=0.26, hspace=0.30
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="pdf")
    plt.close(fig)


def plot_split_1x2(
    data: dict, panels: list[dict], out_path: Path, include_bicubic: bool
) -> None:
    configure_rcparams(base_fontsize=9.8)
    steps = [0] + data["steps"]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.1))
    for ax, panel in zip(axes.flat, panels):
        draw_panel(ax, panel, data, steps, show_xlabel=True)
    add_top_legend(fig, include_bicubic=include_bicubic, y_anchor=0.975)
    fig.subplots_adjust(
        left=0.105, right=0.98, bottom=0.175, top=0.725, wspace=0.29
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="pdf")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--curves-json", default="results/phase3/phase3_val_curves_s231.json"
    )
    p.add_argument("--paper-dir", default="docs/paper/Figures")
    p.add_argument("--slides-dir", default="docs/slides/simplified/figures")
    a = p.parse_args()

    data = json.loads(Path(a.curves_json).read_text(encoding="utf-8"))
    paper_dir = Path(a.paper_dir)
    slides_dir = Path(a.slides_dir)
    slides_dir.mkdir(parents=True, exist_ok=True)

    unified_out = paper_dir / "phase3_val_curves.pdf"
    curve1_out = paper_dir / "phase3_curve1_ocr_boxerr_cer.pdf"
    curve2_out = paper_dir / "phase3_curve2_disag_lpips.pdf"

    plot_unified_2x2(data, unified_out)
    plot_split_1x2(data, PANELS[:2], curve1_out, include_bicubic=True)
    plot_split_1x2(data, PANELS[2:], curve2_out, include_bicubic=False)

    shutil.copy2(curve1_out, slides_dir / curve1_out.name)
    shutil.copy2(curve2_out, slides_dir / curve2_out.name)

    print(f"wrote {unified_out}")
    print(f"wrote {curve1_out}")
    print(f"wrote {curve2_out}")
    print(f"copied split curves to {slides_dir}")


if __name__ == "__main__":
    main()
