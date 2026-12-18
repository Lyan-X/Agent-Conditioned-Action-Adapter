"""Run privileged procedural controls on the exact captured development states."""
import argparse
import json
from pathlib import Path
import time

from acaa_goal03.paired_context_common import SEEDS, SKILLS, load_protocol, sha
from acaa_goal03.physics_cross_skill_v4 import controlled, derived_pairs
from acaa_goal03.physics_oracle_v6 import episode
from acaa_goal03.physics_skill_probe import create_env, setup

ROOT = Path(__file__).resolve().parents[2]


def read_capture(directory):
    rows = [json.loads(line) for line in (directory / "capture.jsonl").read_text(encoding="utf-8").splitlines()]
    if rows[0].get("type") != "session":
        raise ValueError("Missing capture session")
    pairs = {(r["skill"], r["seed"]): r for r in rows[1:]}
    if len(pairs) != len(rows) - 1 or set(pairs) != {(s, n) for s in SKILLS for n in SEEDS}:
        raise ValueError("Incomplete or duplicate capture")
    return pairs


def main():
    p = argparse.ArgumentParser()
    for name in ("libero-source", "candidate-dir", "config-dir", "capture-dir", "output"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    if not a.execute:
        p.error("Physical evaluation requires --execute")
    load_protocol(ROOT)
    capture = Path(a.capture_dir).resolve()
    records = read_capture(capture)
    output = Path(a.output).resolve()
    if output.exists():
        raise FileExistsError(output)
    ControlEnv, np = setup(a.libero_source, a.config_dir)
    registry = json.loads((ROOT / "research/goal03_language/candidate_registry.json").read_text(encoding="utf-8-sig"))
    pairs = derived_pairs(a.libero_source, Path(a.config_dir).resolve(), registry, a.candidate_dir)
    with output.open("x", encoding="utf-8", newline="\n") as out:
        def write(row):
            out.write(json.dumps(row, sort_keys=True) + "\n")
            out.flush()
        write({"type": "session", "scope": "privileged CPU only, no learned policy",
               "seeds": SEEDS, "capture_sha256": sha((capture / "capture.jsonl").read_bytes())})
        for skill in SKILLS:
            paths, goals = pairs[skill]
            for seed in SEEDS:
                record = records[skill, seed]
                for variant in (0, 1):
                    start, cpu = time.perf_counter(), time.process_time()
                    row = {"type": "episode", "skill": skill, "seed": seed, "variant": variant}
                    env = None
                    try:
                        if not record["pair_valid"]:
                            raise ValueError("Capture pair failed audit")
                        if [sha(path.read_text(encoding="utf-8").encode()) for path in paths] != record["bddl_sha256_lf"]:
                            raise ValueError("BDDL differs from capture")
                        state_file = skill + "_" + str(seed) + ".npy"
                        if record["state_file"] != state_file:
                            raise ValueError("Unexpected state filename")
                        state = np.load(capture / state_file, allow_pickle=False)
                        if sha(state.tobytes()) != record["state_sha256"]:
                            raise ValueError("State hash mismatch")
                        env = create_env(ControlEnv, np, paths[variant], seed)
                        env.seed(0)
                        env.reset()
                        env.set_init_state(state)
                        if sha(env.get_sim_state().tobytes()) != record["state_sha256"]:
                            raise ValueError("Restoration differs")
                        for _ in range(10):
                            _, _, done, _ = env.step([0, 0, 0, 0, 0, 0, -1])
                            if done:
                                raise ValueError("Stabilization terminated")
                        stable = sha(env.get_sim_state().tobytes())
                        row["stabilized_state_sha256"] = stable
                        if stable != record["variants"][variant]["stabilized_state_sha256"]:
                            raise ValueError("Stabilized state differs from camera capture")
                        env.seed(0)
                        env.reset()
                        env.set_init_state(state)
                        result = (episode(env, state, goals[variant], goals[1 - variant], np)
                                  if skill == "pick" else controlled(env, skill, variant, goals, np))
                        row.update(result, status="completed")
                    except Exception as exc:
                        row.update(status="error", success=False, error_type=type(exc).__name__, error=str(exc))
                    finally:
                        if env is not None:
                            env.close()
                    row.update(seconds=time.perf_counter() - start, cpu_seconds=time.process_time() - cpu)
                    write(row)


if __name__ == "__main__":
    main()
