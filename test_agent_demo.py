import unittest

import agent_demo


class FakeClient:
    """Returns a malformed expression first (broken mode), then a summary."""

    def __init__(self, expression="45x6.5+120"):
        self.expression = expression
        self.prompts = []

    def chat(self, prompt):
        self.prompts.append(prompt)
        if "expression" in prompt.lower():
            return agent_demo.ModelReply(self.expression, 100, 5)
        return agent_demo.ModelReply("Total: 412.50 EUR.", 50, 6)


class TestCalculate(unittest.TestCase):
    def test_calculate(self):
        self.assertEqual(agent_demo.tool_calculate("45*6.5+120"), 412.5)

    def test_calculate_rejects_code_and_x(self):
        for bad in ["__import__('os')", "45x6.5+120", "open('/etc/passwd')"]:
            with self.assertRaises((ValueError, SyntaxError)):
                agent_demo.tool_calculate(bad)


class TestAgentTrace(unittest.TestCase):
    def setUp(self):
        agent_demo.SPANS.clear()

    def test_fixed_trace_shape_and_tokens(self):
        answer = agent_demo.run_agent(FakeClient("45*6.5+120"), mode="fixed")
        ops = [s.op for s in agent_demo.SPANS]
        self.assertIn("gen_ai.invoke_agent", ops)
        self.assertEqual(ops.count("gen_ai.chat"), 2)
        self.assertEqual(ops.count("gen_ai.execute_tool"), 1)
        chat = [s for s in agent_demo.SPANS if s.op == "gen_ai.chat"][0]
        self.assertEqual(chat.attributes["gen_ai.usage.input_tokens"], 100)
        self.assertEqual(chat.attributes["gen_ai.usage.total_tokens"], 105)
        self.assertIn("412.50", answer)

    def test_broken_mode_shows_failed_tool_then_retry(self):
        agent_demo.run_agent(FakeClient(), mode="broken")
        tools = [s for s in agent_demo.SPANS if s.op == "gen_ai.execute_tool"]
        self.assertEqual(len(tools), 2)
        self.assertIsNotNone(tools[0].error)
        self.assertIsNone(tools[1].error)

    def test_broken_prompt_is_stuffed_fixed_is_not(self):
        broken, fixed = FakeClient(), FakeClient("45*6.5+120")
        agent_demo.run_agent(broken, mode="broken")
        agent_demo.run_agent(fixed, mode="fixed")
        self.assertGreater(len(broken.prompts[0]), 10 * len(fixed.prompts[0]))

    def test_extract_expression_tiny_model_prose(self):
        self.assertEqual(
            agent_demo.extract_expression("Sure! `45x6,5 + 120 EUR` = 412,50", keep_x=True),
            "45x6.5+120")
        self.assertEqual(
            agent_demo.extract_expression("The expression is 45 × 6.5 + 120."),
            "45*6.5+120")
        # Verbatim real qwen2.5:0.5b replies, 18 dic 2026.
        self.assertEqual(
            agent_demo.extract_expression(
                "6.5 hours x 45 EUR/hour + 120 EUR = 315 EUR", keep_x=True),
            "6.5x45+120")
        self.assertEqual(
            agent_demo.extract_expression(
                "6.5 x 45 EUR + 120 EUR = 3075 EUR", keep_x=True),
            "6.5x45+120")
        with self.assertRaises(ValueError):
            agent_demo.extract_expression("no maths here")

    def test_stub_broken_mode_really_breaks_tool(self):
        agent_demo.run_agent(agent_demo.StubClient(), mode="broken")
        tools = [s for s in agent_demo.SPANS if s.op == "gen_ai.execute_tool"]
        self.assertEqual(len(tools), 2)
        self.assertIsNotNone(tools[0].error)
        self.assertIsNone(tools[1].error)

    def test_wrong_total_fails_loudly(self):
        with self.assertRaises(RuntimeError):
            agent_demo.run_agent(FakeClient("45*6.5+121"), mode="fixed")

    def test_dry_run_stub_is_labelled(self):
        agent_demo.run_agent(agent_demo.StubClient(), mode="fixed")
        chat = [s for s in agent_demo.SPANS if s.op == "gen_ai.chat"][0]
        self.assertTrue(chat.attributes["invoice_agent.stub_model"])


if __name__ == "__main__":
    unittest.main()
