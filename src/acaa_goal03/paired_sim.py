"""Exclusive-goal evaluator for candidate LIBERO pairs. No model or simulator imports."""
from collections import deque
import time
from acaa_goal03.openvla_bridge import action_values, observation_hash


class ExclusiveGoal:
    def __init__(self, correct, other, evaluate):
        if correct == other:
            raise ValueError("Goals must differ")
        self.correct, self.other, self.evaluate = correct, other, evaluate

    def check(self):
        right = bool(self.evaluate(self.correct))
        wrong = bool(self.evaluate(self.other))
        if wrong:
            return "both_goals" if right else "wrong_goal"
        return "correct_goal" if right else None


def run_exclusive(cfg, env, initial_state, text, correct, other, prepare, infer, process, dummy, max_steps, evaluate=None):
    """Only text and observations reach the policy. Stop at the first achieved goal."""
    if not isinstance(text, str) or not text.strip():
        return {"success": False, "failure": "upstream_no_text", "steps": 0}
    env.seed(0)
    env.reset()
    obs = env.set_init_state(initial_state)
    monitor = ExclusiveGoal(correct, other, evaluate or env.env._eval_predicate)
    if monitor.check() is not None:
        raise ValueError("A goal is already satisfied at the initial state")
    for _ in range(cfg.num_steps_wait):
        obs, _, done, _ = env.step(dummy(cfg.model_family))
        if done or monitor.check() is not None:
            raise ValueError("A goal or termination occurred during stabilization")
    queue = deque()
    first_block = first_obs_hash = None
    model_seconds = 0.0
    for step in range(max_steps):
        prepared, _ = prepare(obs)
        if not queue:
            if first_obs_hash is None:
                first_obs_hash = observation_hash(prepared)
            start = time.perf_counter()
            actions = list(infer(prepared, text))
            checked = [action_values(a) for a in actions]
            model_seconds += time.perf_counter() - start
            if len(actions) != cfg.num_open_loop_steps:
                raise ValueError("Unexpected action chunk length")
            if first_block is None:
                first_block = checked
            queue.extend(actions)
        action = process(queue.popleft(), cfg.model_family)
        obs, _, done, _ = env.step(action.tolist() if hasattr(action, "tolist") else action)
        outcome = monitor.check()
        if outcome or done:
            return {"success": outcome == "correct_goal", "failure": None if outcome == "correct_goal"
                    else (outcome or "environment_terminated"), "steps": step + 1,
                    "first_block": first_block, "first_observation_sha256": first_obs_hash,
                    "model_seconds": model_seconds}
    return {"success": False, "failure": "timeout", "steps": max_steps,
            "first_block": first_block, "first_observation_sha256": first_obs_hash,
            "model_seconds": model_seconds}
