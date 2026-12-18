import hashlib
import unittest
from types import SimpleNamespace
from acaa_goal03.context_runtime import (canonical_json_hash, generation_index, snapshot_pair,
                                         validate_manifest)
from acaa_goal03.libero_cases import VALIDATION, EVALUATION


class Array:
    def __init__(self, value=b"x"):
        self.value = value

    def tobytes(self):
        return self.value

    def copy(self):
        return Array(self.value)


class Env:
    def __init__(self, value=b"x"):
        self.env, self.value = self, value
        self.parsed_problem = {"initial_state": [["on", "bowl1", "support"], ["on", "bowl2", "support"]]}

    def seed(self, seed):
        pass

    def reset(self):
        pass

    def set_init_state(self, state):
        return {}

    def step(self, action):
        return {}, 0, False, {}

    def _eval_predicate(self, predicate):
        return isinstance(predicate, list) and predicate[-1] == "support"

    def close(self):
        pass


def manifest(split="validation"):
    registry = {"test": True}
    pairs = VALIDATION if split == "validation" else EVALUATION
    audit = [{"predicate": ["on", "bowl1", "support"], "value": True}]
    rows = [{"task_id": t, "state_id": s, "initial_state_sha256": "a"*64,
             "initial_observation_sha256": "b"*64, "s2_image_sha256": "c"*64,
             "initial_relation_audit": audit, "initial_relations_sha256": canonical_json_hash(audit)} for t,s in pairs]
    return registry, {"schema": 1, "registry_sha256": canonical_json_hash(registry),
        "exclusions_sha256": canonical_json_hash(EXCLUSIONS),
        "status": "development" if split == "validation" else "locked_evaluation",
        "split": split, "layouts": rows}


EXCLUSIONS = {"scope": ["stage1", "stage2", "residual", "sealed"], "layout_sha256": [], "state_sha256": []}


class ContextRuntimeTests(unittest.TestCase):
    def test_snapshot_requires_identical_observations(self):
        cfg = SimpleNamespace(num_steps_wait=1, model_family="openvla")
        prepare = lambda obs: ({k: Array() for k in ("full_image","wrist_image","state")}, None)
        snap, _ = snapshot_pair(lambda path: Env(), ["a","b"], [["on","bowl1","plate"],["on","bowl2","plate"]], Array(),
                                cfg, prepare, lambda _: [0]*7)
        self.assertEqual(snap["initial_state_sha256"], hashlib.sha256(b"x").hexdigest())
        counter = iter((b"x", b"y"))
        prepare = lambda obs: ({k: Array(obs["value"]) for k in ("full_image","wrist_image","state")}, None)
        def factory(path):
            env = Env()
            env.set_init_state = lambda state: {"value": path.encode()}
            env.step = lambda action: ({"value": path.encode()}, 0, False, {})
            return env
        with self.assertRaises(ValueError):
            snapshot_pair(factory, ["a","b"], [["on","bowl1","plate"],["on","bowl2","plate"]], Array(), cfg, prepare, lambda _: [0]*7)

    def test_manifest_and_evidence(self):
        registry, m = manifest()
        self.assertEqual(len(validate_manifest(m, registry, exclusions=EXCLUSIONS)), 4)
        m["layouts"].pop()
        with self.assertRaises(ValueError):
            validate_manifest(m, registry, exclusions=EXCLUSIONS)
        registry, m = manifest("evaluation_candidate")
        with self.assertRaises(ValueError):
            validate_manifest(m, registry, exclusions=EXCLUSIONS)
        evidence = {"episodes": [{"source": "scripted_expert", "success": True,
            "task_id": r["task_id"], "state_id": r["state_id"], "variant": v,
            "initial_state_sha256": r["initial_state_sha256"],
            "initial_observation_sha256": r["initial_observation_sha256"]}
            for r in m["layouts"] for v in (0, 1)]}
        m["feasibility_sha256"] = canonical_json_hash(evidence)
        self.assertEqual(len(validate_manifest(m, registry, evidence, EXCLUSIONS)), 8)
        evidence["episodes"].pop()
        with self.assertRaises(ValueError):
            validate_manifest(m, registry, evidence, EXCLUSIONS)

    def test_real_generation_must_match_image(self):
        row = {"record_type":"generation","case":"C1:l:0","arm":"G",
               "image_sha256":"c"*64,"status":"turn_limit","final_text":""}
        self.assertEqual(generation_index([row], {"s2_image_sha256":"c"*64}, "C1","l",0,"G"), "")
        with self.assertRaises(ValueError):
            generation_index([row,row], {"s2_image_sha256":"c"*64}, "C1","l",0,"G")
        with self.assertRaises(ValueError):
            generation_index([row], {"s2_image_sha256":"d"*64}, "C1","l",0,"G")


if __name__ == "__main__":
    unittest.main()
