"""关键流程测试：使用测试替身，不加载模型权重，也不请求大模型 API。"""

import json
import socket
import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock, patch

import gradio as gr
from openai import APIConnectionError

from agent.agent import LLM_PRESETS, DiabetesAgent, check_glucose, create_llm_client, validate_base_url
from web import app


class FakeRisk:
    def __init__(self):
        self.assess_calls = 0

    def assess(self, profile):
        self.assess_calls += 1
        return {"calibrated_probability": 0.123, "raw_probability": 0.48, "level": "中等风险"}

    def explain(self, profile, top_k):
        return {"attention_top": [], "what_if": []}


class FakeRetriever:
    def search(self, query, top_k):
        return []


class AppFlowTests(unittest.TestCase):
    def setUp(self):
        self.risk = FakeRisk()
        self.agent = DiabetesAgent(self.risk, FakeRetriever(), client=None, llm_model=None, max_steps=8)
        state_patch = patch.dict(app.STATE, {"risk": self.risk, "agent": self.agent, "llm_desc": "", "load_error": ""}, clear=True)
        state_patch.start()
        self.addCleanup(state_patch.stop)

    def test_valid_profile_preserves_21_model_features(self):
        profile = app.build_profile(dict(zip(app.INPUT_KEYS, app.EXAMPLE_A, strict=True)))
        model_features = {key: value for key, value in profile.items() if key not in {"sleep_hours", "fasting_glucose", "ogtt_2h", "hba1c"}}
        self.assertEqual(model_features, {
            "HighBP": 1, "HighChol": 1, "CholCheck": 1, "BMI": 30,
            "Smoker": 1, "Stroke": 0, "HeartDiseaseorAttack": 0,
            "PhysActivity": 0, "Fruits": 0, "Veggies": 1,
            "HvyAlcoholConsump": 0, "AnyHealthcare": 1, "NoDocbcCost": 0,
            "GenHlth": 4, "MentHlth": 5, "PhysHlth": 10, "DiffWalk": 0,
            "Sex": 1, "Age": 8, "Education": 4, "Income": 6
        })
        self.assertEqual(profile["fasting_glucose"], 6.5)
        self.assertIsNone(profile["ogtt_2h"])
        self.assertIsNone(profile["hba1c"])

    def test_invalid_measurements_never_reach_prediction(self):
        for key, value in [
            ("height", 99), ("height", None), ("height", float("nan")),
            ("weight", float("inf")), ("MentHlth", 1.5),
            ("fasting_glucose", -1), ("ogtt_2h", float("nan"))
        ]:
            with self.subTest(key=key, value=value):
                values = dict(zip(app.INPUT_KEYS, app.EXAMPLE_A, strict=True))
                values[key] = value
                with self.assertRaises(ValueError):
                    app.build_profile(values)
                with self.assertRaises(gr.Error):
                    app.predict(*(values[field] for field in app.INPUT_KEYS))
        self.assertEqual(self.risk.assess_calls, 0)

    def test_prediction_is_reused_when_generating_advice(self):
        snapshot = app.predict(*app.EXAMPLE_A)[0]
        with patch.object(self.agent, "run", wraps=self.agent.run) as run:
            updates = list(app.generate_advice(snapshot, question="饮食与睡眠", use_llm=False, api_key="", base_url="", model_name=""))
        self.assertEqual(self.risk.assess_calls, 1)
        self.assertIs(run.call_args.args[0], snapshot["profile"])
        self.assertIs(run.call_args.kwargs["assessment"], snapshot["assessment"])
        self.assertIn("12.3%", updates[-1][4])
        self.assertIn("本地指南建议", updates[-1][3])

    def test_init_enables_local_advice_without_api_key(self):
        with patch.object(app, "RiskModel", return_value=self.risk), patch.object(app, "GuidelineRetriever", return_value=FakeRetriever()) as retriever, patch.object(app, "make_llm_client", return_value=(None, None, "")):
            app.init()
        retriever.assert_called_once_with(folder="knowledge")
        snapshot, steps, *_ = app.predict(*app.EXAMPLE_A)
        self.assertIn("获取生活建议", steps)
        updates = list(app.generate_advice(snapshot, question="饮食建议", use_llm=False, api_key="", base_url="", model_name=""))
        self.assertIn("本地指南建议", updates[-1][3])

    def test_fasting_glucose_ranges_and_missing_value(self):
        for value, expected in [(3.0, "低血糖"), (5.2, "正常"), (6.5, "空腹血糖受损"), (7.2, "达到糖尿病诊断阈值")]:
            with self.subTest(value=value):
                self.assertIn(expected, check_glucose({"fasting_glucose": value})["空腹血糖"])
        self.assertEqual(check_glucose({"fasting_glucose": None}), check_glucose({}))

    def test_offline_advice_flags_low_glucose_in_medical_guidance(self):
        values = dict(zip(app.INPUT_KEYS, app.EXAMPLE_B, strict=True))
        values["fasting_glucose"] = 3.0
        snapshot = app.predict(*(values[key] for key in app.INPUT_KEYS))[0]
        updates = list(app.generate_advice(snapshot, question="空腹血糖偏低怎么办？", use_llm=False, api_key="", base_url="", model_name=""))
        guidance = updates[-1][4].partition("### 就医提示")[2]
        self.assertIn("低血糖", guidance)
        self.assertIn("就医", guidance)

    def test_independent_snapshots_do_not_share_health_data(self):
        first = app.predict(*app.EXAMPLE_A)[0]
        second = app.predict(*app.EXAMPLE_B)[0]
        self.assertIsNot(first["profile"], second["profile"])
        self.assertIsNot(first["assessment"], second["assessment"])
        self.assertEqual(first["profile"]["Age"], 8)
        self.assertEqual(second["profile"]["Age"], 2)
        first["profile"]["Age"] = 13
        first["assessment"]["calibrated_probability"] = 0.9
        self.assertEqual(second["profile"]["Age"], 2)
        self.assertEqual(second["assessment"]["calibrated_probability"], 0.123)
        self.assertNotIn("profile", app.STATE)
        self.assertNotIn("assessment", app.STATE)

    def test_editing_clears_previous_results_and_advice_requires_prediction(self):
        reset = app.edit_profile()
        self.assertIsNone(reset[0])
        self.assertTrue(reset[2]["visible"])
        self.assertFalse(reset[3]["visible"])
        self.assertFalse(reset[4]["visible"])
        self.assertEqual(reset[5:], ("", "", "", ""))
        with self.assertRaises(gr.Error):
            list(app.generate_advice(reset[0], question="饮食建议", use_llm=False, api_key="", base_url="", model_name=""))

    def test_online_agent_receives_and_reuses_existing_tool_result(self):
        snapshot = app.predict(*app.EXAMPLE_A)[0]
        for reasoning in ["思考测试", ""]:
            with self.subTest(reasoning_content=reasoning):
                tool_call = SimpleNamespace(id="repeat_risk", function=SimpleNamespace(name="predict_risk", arguments="{}"))
                first_reply = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[tool_call], reasoning_content=reasoning))])
                final_reply = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="测试建议", tool_calls=[]))])
                replies = iter([first_reply, final_reply])
                requests = []

                def create_reply(model, messages, tools):
                    requests.append(deepcopy(messages))
                    return next(replies)

                create = Mock(side_effect=create_reply)
                client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
                online_agent = DiabetesAgent(self.risk, FakeRetriever(), client, llm_model="test-model", max_steps=8)
                events = list(online_agent.run(snapshot["profile"], question="饮食建议", use_llm=True, assessment=snapshot["assessment"], client=None, llm_model=None))
                self.assertEqual(len(requests), 2)
                self.assertEqual([message["role"] for message in requests[0]], ["system", "user"])
                self.assertIn(json.dumps(snapshot["assessment"], ensure_ascii=False), requests[0][0]["content"])
                self.assertEqual(requests[1][2]["tool_calls"][0]["function"]["name"], "predict_risk")
                self.assertEqual(requests[1][2]["reasoning_content"], reasoning)
                self.assertEqual(json.loads(requests[1][3]["content"]), snapshot["assessment"])
                self.assertIs(events[0]["result"], snapshot["assessment"])
                self.assertIs(events[1]["result"], snapshot["assessment"])
                self.assertEqual(events[-1]["mode"], "llm")
        self.assertEqual(self.risk.assess_calls, 1)

    def test_validate_base_url_blocks_non_https_and_private_targets(self):
        with patch("agent.agent.socket.getaddrinfo", return_value=[(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]):
            self.assertEqual(validate_base_url("https://api.deepseek.com/"), "https://api.deepseek.com")
            self.assertEqual(validate_base_url("https://dashscope.aliyuncs.com/compatible-mode/v1/"), "https://dashscope.aliyuncs.com/compatible-mode/v1")

        for bad_url in [
            "",
            "http://api.deepseek.com",
            "https://localhost/v1",
            "https://foo.local/v1",
            "https://metadata.internal/v1",
            "https://redis/v1",
            "https://127.0.0.1/v1",
            "https://10.0.0.1/v1",
            "https://192.168.1.1/v1",
            "https://169.254.169.254/latest/meta-data",
            "https://[::1]/v1",
            "https://[::ffff:127.0.0.1]/v1",
            "https://user:pass@api.deepseek.com",
            "https://api.deepseek.com?key=1"
        ]:
            with self.subTest(bad_url=bad_url), self.assertRaises(ValueError):
                validate_base_url(bad_url)

        with patch("agent.agent.socket.getaddrinfo", return_value=[(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443))]):
            with self.assertRaises(ValueError):
                validate_base_url("https://localtest.me/v1")

    def test_create_llm_client_validates_inputs_and_hides_key(self):
        with self.assertRaises(ValueError):
            create_llm_client(api_key=" ", base_url="https://api.deepseek.com", model="deepseek-chat")
        with self.assertRaises(ValueError):
            create_llm_client(api_key="sk-secret-value", base_url="https://api.deepseek.com", model=" ")
        with patch("agent.agent.socket.getaddrinfo", return_value=[(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]), patch("openai.OpenAI") as openai_cls:
            client, model_name, desc = create_llm_client(api_key="sk-secret-value", base_url="https://api.deepseek.com/", model="deepseek-chat")
        self.assertIs(client, openai_cls.return_value)
        self.assertEqual(model_name, "deepseek-chat")
        self.assertNotIn("sk-secret-value", desc)
        openai_cls.assert_called_once_with(api_key="sk-secret-value", base_url="https://api.deepseek.com", timeout=60, max_retries=1)

    def test_byok_preset_and_per_request_isolation(self):
        self.assertEqual(app.toggle_llm_config(True)["visible"], True)
        self.assertEqual(app.toggle_llm_config(False)["visible"], False)
        self.assertEqual(app.apply_llm_preset("DeepSeek"), (LLM_PRESETS["DeepSeek"]["base_url"], LLM_PRESETS["DeepSeek"]["model"]))
        self.assertEqual(app.apply_llm_preset("自定义 OpenAI 兼容接口"), ("", ""))

        snapshot = app.predict(*app.EXAMPLE_A)[0]
        with self.assertRaises(gr.Error):
            list(app.generate_advice(snapshot, question="饮食建议", use_llm=True, api_key="", base_url="https://api.deepseek.com", model_name="deepseek-chat"))

        secret_key = "sk-user-private-key-123456"
        final_reply = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="个性建议内容", tool_calls=[]))])
        temp_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=Mock(return_value=final_reply))))
        with patch.object(app, "create_llm_client", return_value=(temp_client, "deepseek-chat", "deepseek-chat（https://api.deepseek.com）")) as factory:
            updates = list(app.generate_advice(snapshot, question="饮食建议", use_llm=True, api_key=secret_key, base_url="https://api.deepseek.com", model_name="deepseek-chat"))
        factory.assert_called_once_with(api_key=secret_key, base_url="https://api.deepseek.com", model="deepseek-chat")
        self.assertIsNone(self.agent.client)
        self.assertIsNone(self.agent.llm_model)
        self.assertIn("deepseek-chat", updates[-1][3])
        self.assertEqual(updates[-1][4], "个性建议内容")
        for output in updates[-1][3:6]:
            self.assertNotIn(secret_key, str(output))

    def test_byok_api_error_falls_back_without_leaking_key(self):
        snapshot = app.predict(*app.EXAMPLE_A)[0]
        secret_key = "sk-fallback-secret-999"
        failing_create = Mock(side_effect=APIConnectionError(request=Mock()))
        failing_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=failing_create)))
        with patch.object(app, "create_llm_client", return_value=(failing_client, "deepseek-chat", "deepseek-chat")):
            updates = list(app.generate_advice(snapshot, question="饮食建议", use_llm=True, api_key=secret_key, base_url="https://api.deepseek.com", model_name="deepseek-chat"))
        self.assertIn("本地指南建议", updates[-1][3])
        self.assertIn("APIConnectionError", updates[-1][5])
        for output in updates[-1][3:6]:
            self.assertNotIn(secret_key, str(output))


if __name__ == "__main__":
    unittest.main()
