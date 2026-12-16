"""Publishable aggregate for the fixed primary matrix before supplementary runs."""
import argparse
import hashlib
import json
from pathlib import Path

from run_stage1 import jobs
from summarize_results import compare, nuisance_change, summarize


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--primary", type=Path, required=True)
    parser.add_argument("--task0-contexts", type=Path, required=True)
    parser.add_argument("--task1-contexts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    contexts = [{r["key"]: r for r in read(p / "manifest.json")["records"]}
                for p in (args.task0_contexts, args.task1_contexts)]
    reports, sources = [{}, {}], [{}, {}]
    for label, task, arm, variant, guard in jobs():
        path = args.primary / label / "report.json"
        report = read(path)
        if (len(report["episodes"]) != 80 or report["arm"] != arm or report["split"] != "test"
                or report["release_guard"] != guard or report["swap_context"] != (variant == "swap")):
            raise ValueError("Unexpected primary protocol " + label)
        if label.startswith("G14_"):
            name = arm
        elif variant == "swap":
            name = arm + "_swap"
        elif variant == "nuisance":
            name = "nuisance"
        elif arm == "latent_last":
            name = "latent_last"
        else:
            name = "latent_noguard"
        reports[task][name] = report
        sources[task][name] = {"run": label, "checkpoint_sha256": report["checkpoint_sha256"],
            "private_report_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    args.output.mkdir(parents=True, exist_ok=False)
    for task in (0, 1):
        groups = {}
        for name, report in reports[task].items():
            raw = summarize(report, contexts[task], include_staged=False)
            groups[name] = {family: {k: value[k] for k in
                ("episodes", "successes", "pairs", "both_success", "pair_success",
                 "pair_success_ci95", "wrong_target", "paired_first_action_mean_absolute_change")}
                for family, value in raw.items()}
        differences = {name: compare(reports[task]["latent"], report)
                       for name, report in reports[task].items() if name != "latent"}
        output = {"task": task, "sources": sources[task], "summaries": groups,
                  "latent_minus": differences,
                  "nuisance_first_action_change": nuisance_change(reports[task]["latent"], reports[task]["nuisance"])
                      if "nuisance" in reports[task] else None,
                  "uncertainty": "2000 paired scene bootstrap resamples within family, seed 7"}
        with (args.output / f"PRIMARY_task{task}.json").open("x", encoding="utf-8") as stream:
            json.dump(output, stream, indent=2)
            stream.write("\n")
    print("Primary aggregate complete")


if __name__ == "__main__":
    main()
