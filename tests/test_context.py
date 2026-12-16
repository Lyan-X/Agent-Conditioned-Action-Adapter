import unittest

from acaa.context import AgentContext, ForwardRecord, ToolCall, ToolRegistry


class ContextTests(unittest.TestCase):
    def test_tool_registry_executes_and_records_actual_return(self):
        observed = {"target": "left"}
        calls = []

        def query_target():
            calls.append("executed")
            return {"target": observed["target"], "source": "scenario database"}

        context = AgentContext(task_id="pair-001-A", user_goal="pick the assigned object")
        registry = ToolRegistry()
        registry.register("query_target", query_target)

        result = registry.invoke(ToolCall("call-1", "query_target", {}), context)

        self.assertEqual(calls, ["executed"])
        self.assertTrue(result.ok)
        self.assertEqual(result.result, {"target": "left", "source": "scenario database"})
        self.assertEqual([m.role for m in context.messages], ["assistant", "tool"])
        self.assertEqual(context.messages[-1].call_id, "call-1")
        self.assertEqual(context.messages[-1].content["target"], "left")

    def test_forward_provenance_is_separate_from_external_messages(self):
        context = AgentContext(task_id="t", user_goal="move")
        context.append("tool", {"target": "right"}, "tool:query", "call-1")
        digest = "a" * 64
        context.append_forward(
            ForwardRecord(
                model_id="candidate",
                model_revision="rev",
                input_sha256=digest,
                token_ids_sha256=digest,
                selected_layers=[2, 4],
                hidden_shapes=[[1, 12, 64], [1, 12, 64]],
                message_token_spans={"call-1": [8, 11]},
            )
        )

        self.assertEqual(len(context.messages), 1)
        self.assertEqual(context.forwards[0].message_token_spans["call-1"], [8, 11])
        self.assertEqual(len(context.digest()), 64)


if __name__ == "__main__":
    unittest.main()
