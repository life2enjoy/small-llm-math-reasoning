"""Summarize evaluation runs or regenerate reports from a saved metrics CSV."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

MODEL_ORDER = ["Qwen2.5-1.5B-Instruct", "Qwen2.5-3B-Instruct", "Llama-3.2-1B-Instruct", "Llama-3.2-3B-Instruct"]
MODEL_LABEL = {"Qwen2.5-1.5B-Instruct": "Qwen2.5-1.5B", "Qwen2.5-3B-Instruct": "Qwen2.5-3B",
               "Llama-3.2-1B-Instruct": "Llama-3.2-1B", "Llama-3.2-3B-Instruct": "Llama-3.2-3B"}
METHOD_ORDER = ["direct", "zs_cot", "fs_cot", "fs_cot_sc"]
METHOD_LABEL = {"direct": "Direct answer", "zs_cot": "Zero-shot CoT", "fs_cot": "Few-shot CoT",
                "fs_cot_sc": "Few-shot CoT +\nself-consistency"}
DATASET_LABEL = {"gsm8k": "GSM8K", "svamp": "SVAMP"}

# one color per model, same in every figure
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"


def load_metrics(results: Path) -> pd.DataFrame:
    rows = [json.loads(p.read_text()) for p in results.glob("*/*/*.metrics.json")]
    if not rows:
        raise SystemExit(f"no metrics found under {results}/")
    df = pd.DataFrame(rows)
    df["accuracy"] = df["accuracy"] * 100
    return df


def dataset_label(dataset: str, rows: pd.DataFrame) -> str:
    counts = rows.loc[rows["dataset"] == dataset, "n_problems"].unique()
    label = DATASET_LABEL.get(dataset, dataset)
    return f"{label} ({counts[0]:,})" if len(counts) == 1 else label


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=INK2, length=0, labelsize=10)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def bar_group(ax, groups, series, values, colors, width=0.8):
    """Grouped bar chart: values[series][group], NaN = missing."""
    n = len(series)
    bw = width / n
    for si, (name, color) in enumerate(zip(series, colors)):
        label = name
        for gi, _ in enumerate(groups):
            v = values[si][gi]
            if pd.isna(v):
                continue
            x = gi - width / 2 + bw * (si + 0.5)
            ax.bar(x, v, bw - 0.02, color=color, edgecolor=SURFACE, linewidth=2, label=label)
            label = None
            ax.text(x, v + 1, f"{v:.0f}", ha="center", va="bottom", fontsize=8, color=INK2)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups)
    ax.set_ylim(0, 105)


def fig_prompting(df: pd.DataFrame, out: Path):
    base = df[df["tag"].isin(MODEL_ORDER)]
    models = [m for m in MODEL_ORDER if m in set(base["tag"])]
    datasets = [d for d in DATASET_LABEL if d in set(base["dataset"])]
    if not datasets:
        return
    fig, axes = plt.subplots(1, len(datasets), figsize=(6.5 * len(datasets), 4.6), sharey=True, squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    for ax, d in zip(axes[0], datasets):
        style_axes(ax)
        sub = base[base["dataset"] == d].set_index(["tag", "method"])["accuracy"]
        vals = [[sub.get((m, meth), float("nan")) for meth in METHOD_ORDER] for m in models]
        bar_group(ax, [METHOD_LABEL[x] for x in METHOD_ORDER], [MODEL_LABEL[m] for m in models], vals,
                  [SERIES[MODEL_ORDER.index(m)] for m in models])
        ax.set_title(dataset_label(d, base), color=INK, fontsize=12, loc="left", pad=10)
    axes[0][0].set_ylabel("Accuracy (%)", color=INK2)
    legend = {}
    for ax in axes[0]:
        handles, labels = ax.get_legend_handles_labels()
        legend.update(zip(labels, handles))
    fig.legend(legend.values(), legend.keys(), frameon=False, fontsize=10, labelcolor=INK2, loc="upper left",
               ncol=len(models), bbox_to_anchor=(0.01, 0.93))
    fig.suptitle("Accuracy by prompting method and model", color=INK, fontsize=14, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    plt.close(fig)


# (result tag, legend label, color, checkpoint dir)
LORA_VARIANTS = [
    ("Qwen2.5-1.5B-Instruct-LoRA", "LoRA on human-written solutions", "#e87ba4", "qwen2.5-1.5b-gsm8k-lora"),
    ("Qwen2.5-1.5B-Instruct-RFT-LoRA", "LoRA on self-generated correct solutions", "#008300",
     "qwen2.5-1.5b-gsm8k-rft-lora"),
]


def fig_lora(df: pd.DataFrame, out: Path):
    zs = df[(df["method"] == "zs_cot") & df["dataset"].isin(DATASET_LABEL)]
    variants = [v for v in LORA_VARIANTS if (zs["tag"] == v[0]).any()]
    if not variants:
        return

    def get(tag, d):
        sel = zs[(zs["tag"] == tag) & (zs["dataset"] == d)]["accuracy"]
        return sel.mean() if len(sel) else float("nan")

    series = [("Qwen2.5-1.5B-Instruct", "Base model", SERIES[0])] + [(t, l, c) for t, l, c, _ in variants]
    zs = zs[zs["tag"].isin([tag for tag, _, _ in series])]
    datasets = [d for d in DATASET_LABEL if d in set(zs["dataset"])]
    vals = [[get(t, d) for d in datasets] for t, _, _ in series]
    fig, ax = plt.subplots(figsize=(7, 4.4))
    fig.patch.set_facecolor(SURFACE)
    style_axes(ax)
    bar_group(ax, [dataset_label(d, zs) for d in datasets], [l for _, l, _ in series], vals, [c for _, _, c in series],
              width=0.7)
    ax.set_ylabel("Accuracy (%)", color=INK2)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="lower left", ncol=1, bbox_to_anchor=(0, 1.0))
    ax.set_title("Qwen2.5-1.5B fine-tuning on GSM8K train (zero-shot CoT eval)", color=INK, fontsize=12,
                 loc="left", pad=62)
    fig.tight_layout()
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def fig_loss(ckpt_root: Path, out: Path):
    curves = []
    for _, label, color, d in LORA_VARIANTS:
        log = ckpt_root / d / "log_history.json"
        if log.exists():
            hist = [h for h in json.loads(log.read_text()) if "loss" in h]
            if hist:
                curves.append((label, color, hist))
    if not curves:
        return
    fig, ax = plt.subplots(figsize=(7, 3.8))
    fig.patch.set_facecolor(SURFACE)
    style_axes(ax)
    # x-axis is epoch because the two runs have different numbers of steps
    for label, color, hist in curves:
        ax.plot([h["epoch"] for h in hist], [h["loss"] for h in hist], color=color, linewidth=2, label=label)
    ax.set_xlabel("Epoch", color=INK2)
    ax.set_ylabel("Training loss", color=INK2)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="upper right")
    ax.set_title("LoRA training loss (Qwen2.5-1.5B, GSM8K train)", color=INK, fontsize=12, loc="left")
    fig.tight_layout()
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def accuracy_table(df: pd.DataFrame) -> str:
    table = df.pivot_table(index=["dataset", "tag"], columns="method", values="accuracy")
    table = table.reindex(columns=METHOD_ORDER)
    methods = [METHOD_LABEL[method].replace("\n", " ") for method in METHOD_ORDER]
    lines = ["# Benchmark accuracy", "", "A dash indicates an unevaluated setting."]
    for dataset, rows in table.groupby(level="dataset", sort=False):
        lines.extend([
            "", f"## {dataset_label(dataset, df)}", "",
            "| Model | " + " | ".join(methods) + " |",
            "| --- | " + " | ".join(["---:"] * len(methods)) + " |",
        ])
        for (_, tag), scores in rows.iterrows():
            cells = [f"{score:.1f}%" if pd.notna(score) else "\u2014" for score in scores]
            tag = tag.replace("|", r"\|")
            lines.append("| " + " | ".join([tag, *cells]) + " |")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--results", type=Path, default=Path("results"), help="directory of per-run JSON metrics")
    source.add_argument("--metrics-csv", type=Path, help="saved all_metrics.csv with accuracy in percent")
    p.add_argument("--checkpoints", default="checkpoints", help="folder holding the LoRA run directories")
    p.add_argument("--out", default="reproduced_reports", help="output directory (default: %(default)s)")
    args = p.parse_args()
    df = pd.read_csv(args.metrics_csv) if args.metrics_csv else load_metrics(args.results)
    if df.empty:
        p.error("no metrics to report")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.sort_values(["dataset", "tag", "method"]).to_csv(out / "all_metrics.csv", index=False)
    (out / "accuracy_table.md").write_text(accuracy_table(df), encoding="utf-8")

    fig_prompting(df, out / "fig_prompting.png")
    fig_lora(df, out / "fig_lora.png")
    fig_loss(Path(args.checkpoints), out / "fig_loss.png")
    print(f"saved tables and figures to {out}/")


if __name__ == "__main__":
    main()
