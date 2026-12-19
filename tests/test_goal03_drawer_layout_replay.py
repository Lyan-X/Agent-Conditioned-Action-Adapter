import unittest
from acaa_goal03.drawer_layout_replay import CheckedEnv, verify


class ReplayTests(unittest.TestCase):
    def test_protocol_and_audit_are_locked(self):
        self.assertEqual(verify()["seed"],7711001)

    def test_proxy_forwards_steps(self):
        class Fake:
            env=object()
            def step(self,action): return action
        p=CheckedEnv(Fake(),[0,0,0])
        self.assertEqual(p.step([1]),[1])
        self.assertEqual(p.steps,1)


if __name__=="__main__":
    unittest.main()
