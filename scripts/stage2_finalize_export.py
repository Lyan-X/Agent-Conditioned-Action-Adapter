"""Collect the fixed Stage 2 result matrix and sanitized resource reports.

The source roots are the outputs of the documented study commands. This script
refuses an incomplete matrix and never changes the original runs.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

TASKS = (0, 1, 2, 8)
SEEDS = (7, 19, 31)
RESOURCE_FIELDS = {"gpu", "sample_count", "peak_device_memory_mib", "peak_utilization_pct",
                   "peak_power_w", "disk_free_change_bytes", "wall_seconds", "exit_code"}


def sources(root):
    result = []

    def add(label, name, marker):
        path = root / name
        if not (path / marker).is_file():
            raise ValueError("Missing completed run: " + name + "/" + marker)
        result.append(label + "=" + str(path))

    for label, folder, marker in (
        ("oracle", "stage2_matrix_oracle_001", "t0_oracle_identity/report.json"),
        ("grounded", "stage2_matrix_grounded_001", "t0_grounded_s7/report.json"),
        ("noguard", "stage2_matrix_noguard_001", "t0_stage1_latent/report.json"),
        ("baselines", "stage2_matrix_baselines_001", "t0_stage1_generated/report.json"),
        ("replicas", "stage2_replicated_eval_001", "t0_s7_latent/report.json"),
    ):
        add(label, folder, marker)
    for task in TASKS:
        for seed in SEEDS:
            suffix = f"t{task}_s{seed}"
            for label, folder, marker in (
                ("guard", f"stage2_materialized_guard_{suffix}", "clean_latent_invariant/report.json"),
                ("anchor", f"stage2_materialized_anchor_{suffix}_001", "clean_anchored_tool/report.json"),
                ("text", f"stage2_materialized_text_{suffix}_001", "clean_pretrained_text/report.json"),
                ("relative", f"stage2_relative_materialized_{suffix}_001", "clean_relative_anchored/report.json"),
                ("reloracle", f"stage2_relative_oracle_{suffix}_001", "report.json"),
            ):
                add(label + "_" + suffix, folder, marker)
            if task in (2, 8) or seed != 7:
                add("origoracle_" + suffix, f"stage2_original_oracle_{suffix}_001", "report.json")
    for task in (0, 1):
        add(f"noguard_context_t{task}_s7", f"stage2_materialized_noguard_t{task}_s7",
            "clean_latent_invariant/report.json")
        for seed in (19, 31):
            suffix = f"t{task}_s{seed}"
            add("noguard_context_" + suffix, f"stage2_noguard_extra_materialized_{suffix}_001",
                "clean_latent_invariant/report.json")
        for seed in SEEDS:
            suffix = f"t{task}_s{seed}"
            add("noguard_anchor_" + suffix, f"stage2_noguard_anchor_{suffix}_001",
                "clean_anchored_tool/report.json")
    return result


def resource_report(root):
    records = []
    folders = list(root.glob("stage2_aux_*_001_logs")) + [
        root / ("stage2_matrix_" + phase + "_001") / "logs"
        for phase in ("oracle", "grounded", "noguard", "baselines")]
    paths = [(folder.name, path) for folder in sorted(folders)
             for path in sorted(folder.glob("*.resource.json"))]
    paths += [("preliminary", path) for path in sorted(root.glob("stage2_*.resource.json"))]
    for group, path in paths:
        record = json.loads(path.read_text(encoding="utf-8"))
        if set(record) != RESOURCE_FIELDS:
            raise ValueError("Unexpected public resource fields")
        records.append({"group": group, "attempt": path.name.removesuffix(".resource.json"),
                        "measurements": record})
    return {"scope": "Per-job sanitized resource measurements, including failed attempts", "records": records}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("outputs"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--resources", type=Path, required=True)
    a = p.parse_args()
    selected = sources(a.root)
    if a.output.exists() or a.resources.exists():
        raise ValueError("Use new export paths")
    resources = resource_report(a.root)
    if not resources["records"]:
        raise ValueError("No resource reports found")
    subprocess.run([sys.executable, "scripts/stage2_export_runs.py", "--source", *selected,
                    "--output", str(a.output)], check=True)
    with a.resources.open("x", encoding="utf-8") as stream:
        json.dump(resources, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
