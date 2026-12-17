"""Render Stage 2 tables and figures from measured, exported statistics.

Requires Matplotlib only when figures are requested. No simulation is run.
"""
import argparse
import json
from pathlib import Path

TASKS = (0, 1, 2, 8)
METHODS = (
    ("current_only", "Current only"),
    ("stage1_subgoal", "Stage 1 rendered subgoal"),
    ("stage1_generated", "Stage 1 generated subgoal"),
    ("stage1_latent", "Stage 1 latent"),
    ("stage1_latent_last", "Stage 1 latent, last layer"),
    ("stage1_text", "Stage 1 full text"),
    ("stage1_structured", "Stage 1 structured"),
    ("replica_latent", "Stage 1 latent, 3 seeds"),
    ("replica_text", "Stage 1 text, 3 seeds"),
    ("replica_structured", "Stage 1 structured, 3 seeds"),
    ("pretrained_text", "Pretrained text"),
    ("latent_plain", "Final tokens, clean"),
    ("latent_invariant", "Final tokens, paired"),
    ("anchored_tool", "Tool span, paired"),
    ("anchored_tool_clean", "Tool span, clean"),
    ("anchored_tool_last", "Tool span, last layer"),
    ("anchored_final_last", "Final tokens, last layer"),
    ("relative_anchored", "Relative control, tool span"),
    ("relative_oracle", "Relative control, oracle"),
    ("oracle_identity", "Oracle identity"),
    ("oracle_pixel", "Oracle pixel"),
    ("oracle_position", "Oracle position"),
    ("oracle_waypoint", "Scripted waypoint"),
)
VARIANTS = ("clean", "metadata", "format", "paraphrase", "history", "position",
            "distractor_tool", "distractor_object")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lookup(summary, task, mode, family, variant="clean", guard=True):
    matches = [r for r in summary["summaries"] if r["task"] == task and r["mode"] == mode
               and r["variant"] == variant and r["guard"] == guard and r["family"] == family]
    if not matches and family != "shared":
        matches = [r for r in summary["summaries"] if r["task"] == task and r["mode"] == mode
                   and r["variant"] == variant and r["guard"] == guard and r["family"] == "shared"]
    if len(matches) > 1:
        raise ValueError("Duplicate summary group")
    return matches[0] if matches else None


def percent_cell(row):
    if not row:
        return "--"
    metric = row["metrics"]["paired_success"]
    lo, hi = metric["ci95_crossed_bootstrap"]
    return f'{100 * metric["mean"]:.0f} [{100 * lo:.0f}, {100 * hi:.0f}]'


def tables(summary):
    chunks = []
    for family in ("tool", "history"):
        lines = [r"\begin{table}[ht]", r"\centering", r"\small",
                 r"\begin{tabular}{lrrrr}", r"\toprule",
                 r"Method & Task 0 & Task 1 & Task 2 & Task 8 \\", r"\midrule"]
        for mode, label in METHODS:
            cells = [percent_cell(lookup(summary, task, mode, family)) for task in TASKS]
            lines.append(label + " & " + " & ".join(cells) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}",
                  r"\caption{Paired success percentage and 95\% crossed bootstrap interval, "
                  + family + r" context. Shared oracle conditions are shown in both tables. "
                  + r"Missing conditions are marked with dashes.}",
                  r"\end{table}"]
        chunks.append("\n".join(lines))
    return "\n\n".join(chunks) + "\n"


def figures(summary, training, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"svg.hashsalt": "acaa-stage2", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False})
    folder.mkdir(parents=True, exist_ok=True)
    def save(fig, name):
        fig.savefig(folder / name, bbox_inches="tight", metadata={"Date": None, "Creator": "ACAA"})
        svg = folder / name
        svg.write_bytes(("\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines()) + "\n").encode("utf-8"))
        fig.savefig(folder / name.replace(".svg", ".pdf"), bbox_inches="tight",
                    metadata={"CreationDate": None, "ModDate": None, "Creator": "ACAA"})
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    for report in training["reports"]:
        for ax, name in zip(axes, ("visual", "controller")):
            ax.plot(range(1, len(report[name]["validation_history"]) + 1),
                    report[name]["validation_history"], label=f'Seed {report["seed"]}')
    for ax, title in zip(axes, ("Visual detector", "Learned controller")):
        ax.set(title=title, xlabel="Epoch", ylabel="Validation loss")
        ax.legend(frameon=False)
    fig.tight_layout()
    save(fig, "training.svg")

    chosen = ("replica_latent", "replica_text", "replica_structured", "pretrained_text", "latent_invariant",
              "anchored_tool", "relative_anchored", "oracle_position", "relative_oracle", "oracle_waypoint")
    labels = dict(METHODS)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for ax, task in zip(axes.flat, TASKS):
        for i, mode in enumerate(chosen):
            row = lookup(summary, task, mode, "tool")
            if not row:
                ax.text(0.015, i, "not run", va="center", fontsize=7, color="#68747a")
                continue
            metric = row["metrics"]["paired_success"]
            mean = metric["mean"]
            lo, hi = metric["ci95_crossed_bootstrap"]
            ax.barh(i, mean, color="#3a768f" if mode.startswith("anchored") else "#8298a3", height=0.7)
            ax.errorbar(mean, i, xerr=[[max(0, mean-lo)], [max(0, hi-mean)]],
                        color="#253541", fmt="none", capsize=2)
        ax.set_yticks(range(len(chosen)), [labels[m] for m in chosen])
        ax.invert_yaxis()
        ax.set(xlim=(0, 1.04), title=f"Task {task}", xlabel="Paired success")
        ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    save(fig, "paired_transfer.svg")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, task in zip(axes, (0, 1)):
        styles = (("latent_invariant", "#2767a2", "o", "-"),
                  ("anchored_tool", "#d17a18", "s", "--"),
                  ("anchored_tool_clean", "#287d35", "^", ":"),
                  ("relative_anchored", "#b83c3c", "D", "-."))
        for index, (mode, color, marker, style) in enumerate(styles):
            ys = []
            for variant in VARIANTS:
                row = lookup(summary, task, mode, "tool", variant)
                ys.append(row["metrics"]["paired_success"]["mean"] if row else float("nan"))
            ax.plot(range(len(VARIANTS)), ys, color=color, linestyle=style, marker=marker,
                    markevery=(index, len(styles)), label=labels[mode])
        ax.set_xticks(range(len(VARIANTS)), [v.replace("_", " ") for v in VARIANTS], rotation=45, ha="right")
        ax.set(title=f"Task {task}", ylim=(-0.03, 1.03), ylabel="Paired success")
        ax.grid(axis="y", alpha=0.2)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save(fig, "context_robustness.svg")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--summary", required=True, type=Path)
    p.add_argument("--training", required=True, type=Path)
    p.add_argument("--tables", required=True, type=Path)
    p.add_argument("--figure-dir", type=Path)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    if a.tables.exists() and not a.overwrite:
        raise ValueError("Table output exists")
    if a.figure_dir and a.figure_dir.exists() and any(a.figure_dir.iterdir()) and not a.overwrite:
        raise ValueError("Figure output exists")
    summary = read(a.summary)
    a.tables.write_text(tables(summary), encoding="utf-8")
    if a.figure_dir:
        figures(summary, read(a.training), a.figure_dir)


if __name__ == "__main__":
    main()
