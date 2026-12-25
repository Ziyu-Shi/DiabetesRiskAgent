"""糖尿病风险评估界面。在项目根目录运行 python 08_run_web_app.py。"""

import json
import math
from html import escape
from pathlib import Path

import gradio as gr

from agent.agent import LLM_PRESETS, DiabetesAgent, GuidelineRetriever, create_llm_client, make_llm_client
from agent.risk_model import AGE_LABELS, EDU_LABELS, GENHLTH_LABELS, INCOME_LABELS, MODEL_DIR, RiskModel

DEFAULT_QUESTION = "请结合我的健康信息，给出饮食、运动和睡眠方面可执行的建议。"
INPUT_KEYS = [
    "sex", "age", "height", "weight",
    "HighBP", "HighChol", "CholCheck", "Stroke", "HeartDiseaseorAttack", "DiffWalk",
    "Smoker", "PhysActivity", "HvyAlcoholConsump", "Fruits", "Veggies", "sleep_hours",
    "GenHlth", "MentHlth", "PhysHlth", "fasting_glucose", "ogtt_2h", "hba1c",
    "AnyHealthcare", "NoDocbcCost", "Education", "Income"
]
EXAMPLE_A = [
    "男", "55-59 岁", 172, 88, True, True, True, False, False, False,
    True, False, False, False, True, 5.5, "一般", 5, 10, 6.5, None, None,
    True, False, "高中毕业", "24.5-35 万元"
]
EXAMPLE_B = [
    "女", "25-29 岁", 163, 52, False, False, True, False, False, False,
    False, True, False, True, True, 7.5, "很好", 2, 0, None, None, None,
    True, False, "本科及以上", "≥ 52.5 万元"
]
STATE = {"risk": None, "agent": None, "llm_desc": "", "load_error": ""}


def build_profile(values):
    """保留训练使用的 BMI 整数编码；无效输入由用户修正，不静默截断。"""
    for key, label, lower, upper in [
        ("height", "身高", 100, 250), ("weight", "体重", 25, 350),
        ("sleep_hours", "睡眠时长", 3, 12),
        ("MentHlth", "心理状态不佳天数", 0, 30), ("PhysHlth", "身体不适天数", 0, 30)
    ]:
        value = values[key]
        if value is None or not math.isfinite(value) or not lower <= value <= upper:
            raise ValueError(f"请填写有效的{label}（{lower}–{upper}）。")
    for key, labels in [("age", AGE_LABELS), ("GenHlth", GENHLTH_LABELS), ("Education", EDU_LABELS), ("Income", INCOME_LABELS), ("sex", ["女", "男"])]:
        if values[key] not in labels:
            raise ValueError("请完整选择年龄、性别、健康自评、教育程度和收入分档。")
    for key in ["MentHlth", "PhysHlth"]:
        if values[key] != int(values[key]):
            raise ValueError("健康状况的天数必须是整数。")
    bmi = round(values["weight"] / (values["height"] / 100) ** 2)
    if not 12 <= bmi <= 98:
        raise ValueError("身高和体重对应的 BMI 超出当前模型范围（12–98），请核对输入。")
    binary_keys = [
        "HighBP", "HighChol", "CholCheck", "Stroke", "HeartDiseaseorAttack", "DiffWalk",
        "Smoker", "PhysActivity", "HvyAlcoholConsump", "Fruits", "Veggies", "AnyHealthcare", "NoDocbcCost"
    ]
    profile = {key: int(values[key]) for key in binary_keys}
    profile.update({
        "BMI": bmi, "Sex": int(values["sex"] == "男"), "Age": AGE_LABELS.index(values["age"]) + 1,
        "GenHlth": GENHLTH_LABELS.index(values["GenHlth"]) + 1,
        "Education": EDU_LABELS.index(values["Education"]) + 1, "Income": INCOME_LABELS.index(values["Income"]) + 1,
        "MentHlth": int(values["MentHlth"]), "PhysHlth": int(values["PhysHlth"]), "sleep_hours": values["sleep_hours"]
    })
    for key, label in [("fasting_glucose", "空腹血糖"), ("ogtt_2h", "OGTT 2 小时血糖"), ("hba1c", "糖化血红蛋白")]:
        value = values[key]
        if value is not None and (not math.isfinite(value) or value < 0):
            raise ValueError(f"请核对{label}，未检测时留空即可。")
        profile[key] = value if value else None
    return profile


def render_steps(current):
    items = []
    steps = [(1, "填写健康信息", "建立你的健康画像"), (2, "查看风险预测", "了解模型评估结果"), (3, "获取生活建议", "从了解走向行动")]
    for number, title, detail in steps:
        status = "active" if number == current else "done" if number < current else ""
        items.append(f'<div class="step {status}" aria-current="{"step" if number == current else "false"}"><span class="step-number">{number:02d}</span><div><strong>{title}</strong><small>{detail}</small></div></div>')
    return '<nav class="steps" aria-label="评估步骤">' + "".join(items) + "</nav>"


def render_risk(assessment, profile):
    probability = assessment["calibrated_probability"] * 100
    tone = {"低风险": "low", "中等风险": "moderate", "较高风险": "high"}[assessment["level"]]
    return f'''<div class="risk-card {tone}">
        <div class="eyebrow">YOUR HEALTH SNAPSHOT</div>
        <div class="risk-top"><div><h2>糖尿病风险评估</h2><p>模型估计概率 · 先验调整后</p></div><span class="risk-badge">{assessment["level"]}</span></div>
        <div class="probability">{probability:.1f}<span>%</span></div>
        <div class="risk-track" role="meter" aria-label="模型估计概率" aria-valuemin="0" aria-valuemax="100" aria-valuenow="{probability:.1f}"><i style="left: clamp(4px, {probability:.1f}%, calc(100% - 4px))"></i></div>
        <div class="track-labels"><span>0%</span><span>50%</span><span>100%</span></div>
        <div class="result-facts"><div><small>模型输入 BMI</small><strong>{profile["BMI"]}</strong></div><div><small>年龄段</small><strong>{AGE_LABELS[profile["Age"] - 1]}</strong></div><div><small>健康自评</small><strong>{GENHLTH_LABELS[profile["GenHlth"] - 1]}</strong></div></div>
        <p class="risk-note">这是基于调查数据的模型估计，并非未来某段时间内的发病概率或医学诊断。风险分档为演示设定。</p>
    </div>'''


def render_summary(profile):
    concerns = [label for key, label in [("HighBP", "高血压"), ("HighChol", "高胆固醇"), ("DiffWalk", "行走困难")] if profile[key]]
    return f'''<div class="summary-card"><span class="eyebrow">本次健康画像</span><h3>建议将围绕你的实际情况展开</h3><div class="summary-line"><span>每晚睡眠</span><strong>{profile["sleep_hours"]:g} 小时</strong></div><div class="summary-line"><span>近 30 天运动</span><strong>{"有" if profile["PhysActivity"] else "无"}</strong></div><div class="summary-line"><span>已填写的健康状况</span><strong>{"、".join(concerns) or "未勾选上述情况"}</strong></div><p>化验结果用于辅助解读，不参与当前风险模型的计算。</p></div>'''


def render_trace(events, mode):
    labels = {"llm": "在线模型个性化建议", "workflow": "本地指南建议", "running": "正在分析"}
    lines = [f"**{labels[mode]}**", ""]
    for index, event in enumerate(events, 1):
        if event["type"] == "fallback":
            lines.extend([f"> {escape(event['message'])}", ""])
        else:
            payload = json.dumps({"参数": event["args"], "结果": event["result"]}, ensure_ascii=False, indent=2)
            lines.extend([f"**{index:02d} · `{event['name']}`**", "```json", payload, "```", ""])
    return "\n".join(lines)


def toggle_llm_config(enabled):
    return gr.update(visible=bool(enabled))


def apply_llm_preset(provider):
    preset = LLM_PRESETS.get(provider, {"base_url": "", "model": ""})
    return preset["base_url"], preset["model"]


def resolve_llm_override(use_llm, api_key, base_url, model_name):
    """按单次请求解析在线模型客户端；密钥只存在于局部变量，不写入全局状态。"""
    if not use_llm:
        return None, None, ""
    key = (api_key or "").strip()
    if key:
        try:
            client, active_model, _ = create_llm_client(api_key=key, base_url=base_url or "", model=model_name or "")
        except (ValueError, RuntimeError) as error:
            raise gr.Error(str(error)) from error
        return client, active_model, active_model
    if STATE["agent"] is not None and STATE["agent"].client is not None:
        return None, None, STATE["agent"].llm_model or ""
    raise gr.Error("请填写 API Key 以使用在线大模型，或取消勾选改用本地指南建议。")


def predict(*values):
    if STATE["risk"] is None:
        raise gr.Error("风险模型尚未加载。请先训练并保存模型，再重启应用。")
    try:
        profile = build_profile(dict(zip(INPUT_KEYS, values, strict=True)))
    except ValueError as error:
        raise gr.Error(str(error)) from error
    assessment = STATE["risk"].assess(profile)
    snapshot = {"profile": profile, "assessment": assessment}
    return snapshot, render_steps(2), gr.update(visible=False), gr.update(visible=True), gr.update(visible=False), render_risk(assessment, profile), render_summary(profile)


def edit_profile():
    return None, render_steps(1), gr.update(visible=True), gr.update(visible=False), gr.update(visible=False), "", "", "", ""


def generate_advice(snapshot, question, use_llm, api_key, base_url, model_name):
    if snapshot is None:
        raise gr.Error("请先填写信息并完成风险预测。")
    temp_client, temp_model, active_model_label = resolve_llm_override(use_llm=use_llm, api_key=api_key, base_url=base_url, model_name=model_name)
    events = []
    view = [render_steps(3), gr.update(visible=False), gr.update(visible=True)]
    yield (*view, "正在结合你的评估结果，检索生活方式建议…", "", "", gr.update(interactive=False))
    for event in STATE["agent"].run(snapshot["profile"], question.strip() or DEFAULT_QUESTION, use_llm=use_llm, assessment=snapshot["assessment"], client=temp_client, llm_model=temp_model):
        if event["type"] == "final":
            mode = f"在线模型个性化建议（{active_model_label}）" if event["mode"] == "llm" else "本地指南建议（未调用大模型）"
            yield (*view, f"已完成 · {mode}", event["answer"], render_trace(events, event["mode"]), gr.update(interactive=True))
        else:
            events.append(event)
            yield (*view, "正在分析健康信息并整理建议…", "", render_trace(events, "running"), gr.update(interactive=False))


def build_ui():
    has_llm = STATE["agent"] is not None and STATE["agent"].client is not None
    with gr.Blocks(title="知衡 · 糖尿病风险评估", fill_width=True, analytics_enabled=False) as demo:
        snapshot = gr.State(None)
        gr.HTML('''<header class="topbar"><div class="brand"><span class="brand-icon">＋</span><strong>知衡<small>HEALTH COMPASS</small></strong><span class="topbar-tag">个人健康管理助手</span></div></header>''')
        with gr.Row(elem_id="app-layout"):
            with gr.Column(scale=1, min_width=220, elem_id="sidebar"):
                gr.HTML('''<div class="sidebar-title">健康，<br>从了解自己开始。</div><p class="sidebar-intro">把身体的信号，<br>变成可行动的日常。</p><div class="side-label">本次评估</div>''')
                steps = gr.HTML(render_steps(1))
                gr.HTML('''<div class="sidebar-bottom"><div class="side-mark">＋</div><strong>每一个小改变<br>都值得被看见。</strong><p>了解风险，是照顾自己的第一步。</p><span>HEALTH, ONE STEP AT A TIME</span></div>''')
            with gr.Column(scale=4, min_width=320, elem_id="main-content"):
                gr.HTML('''<div class="hero"><div class="eyebrow">KNOW YOURSELF. CARE FOR YOURSELF.</div><h1>多了解一点，<span>健康近一点。</span></h1><p>记录健康信息，了解糖尿病风险，找到适合自己的生活方式。</p><div class="hero-meta"><span>01 填写信息</span><b>→</b><span>02 风险预测</span><b>→</b><span>03 生活建议</span></div></div>''')
                if STATE["risk"] is None:
                    gr.Markdown("**模型待就绪** · 可以填写并浏览界面；加载训练好的模型后即可进行风险评估。", elem_classes="system-notice")
                    with gr.Accordion("查看模型准备说明", open=False):
                        gr.Markdown("在项目根目录运行 `python 05_train_final_model.py`，生成 `saved_model/ftt.pt` 和 `saved_model/meta.json` 后重启。")
                        gr.Textbox(value=STATE["load_error"], label="加载信息", interactive=False)
                with gr.Column(elem_id="input-stage") as input_stage:
                    with gr.Row(elem_classes="section-heading"):
                        gr.Markdown("## 你的健康信息\n公开演示请使用虚构示例，不要提交真实个人健康信息。")
                        with gr.Column(min_width=220, scale=0):
                            with gr.Row():
                                example_a = gr.Button("体验示例 A", size="sm", min_width=100, elem_classes="example-button")
                                example_b = gr.Button("体验示例 B", size="sm", min_width=100, elem_classes="example-button")
                    with gr.Tabs(elem_id="profile-tabs") as profile_tabs:
                        with gr.Tab("01  基本资料", id="basic"):
                            gr.Markdown("### 先从基本信息开始\n身高与体重用于计算 BMI，请确认单位。", elem_classes="tab-heading")
                            with gr.Row():
                                sex = gr.Radio(["女", "男"], value="男", label="生理性别")
                                age = gr.Dropdown(AGE_LABELS, value="40-44 岁", label="年龄段", filterable=False)
                            with gr.Row():
                                height = gr.Number(value=170, minimum=100, maximum=250, label="身高 · cm")
                                weight = gr.Number(value=70, minimum=25, maximum=350, label="体重 · kg")
                            gen_hlth = gr.Radio(GENHLTH_LABELS, value="好", label="你觉得自己的总体健康状况如何？")
                            gr.Markdown("接下来，点击「健康与习惯」补充健康状况与生活习惯。", elem_classes="field-hint")
                        with gr.Tab("02  健康与习惯", id="habits"):
                            gr.Markdown("### 健康状况\n存在以下情况时请勾选。", elem_classes="tab-heading")
                            with gr.Row():
                                high_bp = gr.Checkbox(label="曾被告知有高血压")
                                high_chol = gr.Checkbox(label="曾被告知胆固醇偏高")
                                chol_check = gr.Checkbox(value=True, label="近 5 年查过胆固醇")
                            with gr.Row():
                                stroke = gr.Checkbox(label="有中风史")
                                heart = gr.Checkbox(label="有冠心病 / 心梗史")
                                diff_walk = gr.Checkbox(label="行走或爬楼困难")
                            gr.Markdown("### 日常习惯", elem_classes="tab-heading")
                            with gr.Row():
                                smoker = gr.Checkbox(label="一生累计吸烟 ≥ 100 支")
                                phys_act = gr.Checkbox(value=True, label="近 30 天有休闲锻炼")
                                alcohol = gr.Checkbox(label="大量饮酒", info="男性每周 > 14 杯，女性 > 7 杯（BRFSS 标准杯）")
                            with gr.Row():
                                fruits = gr.Checkbox(value=True, label="每天至少吃一次水果")
                                veggies = gr.Checkbox(value=True, label="每天至少吃一次蔬菜")
                            sleep = gr.Slider(3, 12, value=7, step=0.5, label="平均每晚睡眠 · 小时")
                        with gr.Tab("03  补充信息", id="extra"):
                            gr.Markdown("### 最近 30 天的感受", elem_classes="tab-heading")
                            with gr.Row():
                                ment = gr.Slider(0, 30, value=0, step=1, label="心理状态不佳 · 天")
                                phys = gr.Slider(0, 30, value=0, step=1, label="身体不适 · 天")
                            with gr.Accordion("化验结果 · 选填", open=False):
                                gr.Markdown("未检测可留空。这些结果仅辅助建议，不进入风险模型。")
                                with gr.Row():
                                    fpg = gr.Number(label="空腹血糖 · mmol/L", minimum=0)
                                    ogtt = gr.Number(label="OGTT 2 小时 · mmol/L", minimum=0)
                                    hba1c = gr.Number(label="糖化血红蛋白 · %", minimum=0)
                            gr.Markdown("### 医疗与背景信息\n这些信息参与模型计算，请核对。收入分档由原调查美元区间按约 1:7 换算为人民币。", elem_classes="tab-heading")
                            with gr.Row():
                                insurance = gr.Checkbox(value=True, label="有医疗保险或医疗保障")
                                no_doc = gr.Checkbox(label="过去一年因费用未就医")
                            with gr.Row():
                                edu = gr.Dropdown(EDU_LABELS, value="本科及以上", label="教育程度", filterable=False)
                                income = gr.Dropdown(INCOME_LABELS, value="35-52.5 万元", label="家庭年收入 · 人民币", filterable=False)
                    with gr.Row(elem_classes="action-row"):
                        gr.Markdown("请核对三个页签中的信息，再开始评估。", elem_classes="action-hint")
                        submit = gr.Button("查看我的风险评估  →", variant="primary", interactive=STATE["risk"] is not None)
                with gr.Column(visible=False, elem_id="risk-stage", elem_classes="with-summary") as risk_stage:
                    gr.Markdown("## 了解你的评估结果\n先了解当前风险，再选择下一步的健康行动。", elem_classes="section-heading")
                    risk_out = gr.HTML(elem_id="risk-result")
                    summary_out = gr.HTML(elem_id="risk-summary")
                    with gr.Accordion("这个概率意味着什么？", open=False):
                        gr.Markdown("模型基于美国 BRFSS 2015 调查数据。当前实现对平衡训练数据的输出进行先验调整；这不等于经过临床验证的个体概率，也不能直接推断未来发病风险。分档阈值为演示设定（10% / 30%），对中国人群的适用性尚未验证。")
                    gr.Markdown("### 把评估变成行动\n告诉我们你最关心的方面，生成更适合你的生活建议。", elem_classes="section-heading")
                    question = gr.Textbox(value=DEFAULT_QUESTION, label="你最想改善什么？", lines=2)
                    use_llm = gr.Checkbox(value=False, interactive=True, label="使用在线大模型生成个性化建议（支持 DeepSeek 及 OpenAI 兼容接口）", info="开启后，健康信息、问题和工具结果会发送到所配置的大模型服务；不勾选则使用本地指南建议。")
                    with gr.Column(visible=False, elem_id="llm-config") as llm_config:
                        llm_hint = "已检测到环境变量默认服务，留空 API Key 将直接沿用默认配置；填入下方字段可在本次请求临时切换其他密钥或模型。密钥仅用于本次请求，不落盘、不写入工具轨迹。所选模型需支持工具调用（Function Calling），接口地址仅允许 HTTPS 公网域名。" if has_llm else "请填入你自己的 API Key 启用在线建议；密钥仅用于本次请求，不会被服务器保存，也不会写入工具轨迹。所选模型需支持工具调用（Function Calling），接口地址仅允许 HTTPS 公网域名。"
                        gr.Markdown(llm_hint, elem_classes="field-hint")
                        with gr.Row():
                            llm_provider = gr.Dropdown(list(LLM_PRESETS), value="DeepSeek", label="模型服务商预设", filterable=False)
                            llm_api_key = gr.Textbox(value="", type="password", label="API Key · 仅用于本次请求", placeholder="输入 sk-... 密钥（不保存）")
                        with gr.Row():
                            llm_base_url = gr.Textbox(value=LLM_PRESETS["DeepSeek"]["base_url"], label="接口地址（Base URL）", placeholder="https://api.deepseek.com")
                            llm_model = gr.Textbox(value=LLM_PRESETS["DeepSeek"]["model"], label="模型名称（Model）", placeholder="deepseek-chat")
                    with gr.Row(elem_classes="action-row"):
                        back = gr.Button("←  修改健康信息", variant="secondary")
                        advise = gr.Button("生成我的生活建议  →", variant="primary")
                with gr.Column(visible=False, elem_id="advice-stage") as advice_stage:
                    gr.Markdown("## 让健康改变，从今天开始\n根据本次评估，为你整理的生活方式建议。", elem_classes="section-heading")
                    advice_status = gr.Markdown(elem_classes="advice-status")
                    advice_out = gr.Markdown(elem_id="advice-content")
                    with gr.Accordion("查看分析过程与工具结果", open=False, elem_id="trace-panel"):
                        trace_out = gr.Markdown(elem_id="trace-content")
                    restart = gr.Button("←  修改信息，重新评估", variant="secondary")
                gr.HTML('''<footer class="page-footer"><span>知衡 · 关心每一步健康选择</span><span>课程演示 · 结果供参考，不能替代医生诊断</span></footer>''')
        inputs = [sex, age, height, weight, high_bp, high_chol, chol_check, stroke, heart, diff_walk, smoker, phys_act, alcohol, fruits, veggies, sleep, gen_hlth, ment, phys, fpg, ogtt, hba1c, insurance, no_doc, edu, income]
        submit.click(predict, inputs=inputs, outputs=[snapshot, steps, input_stage, risk_stage, advice_stage, risk_out, summary_out], concurrency_limit=1)
        example_a.click(lambda: EXAMPLE_A, outputs=inputs)
        example_b.click(lambda: EXAMPLE_B, outputs=inputs)
        edit_outputs = [snapshot, steps, input_stage, risk_stage, advice_stage, risk_out, summary_out, advice_out, trace_out]
        back.click(edit_profile, outputs=edit_outputs).then(lambda: gr.Tabs(selected="basic"), outputs=profile_tabs)
        restart.click(edit_profile, outputs=edit_outputs).then(lambda: gr.Tabs(selected="basic"), outputs=profile_tabs)
        use_llm.change(toggle_llm_config, inputs=[use_llm], outputs=[llm_config])
        llm_provider.change(apply_llm_preset, inputs=[llm_provider], outputs=[llm_base_url, llm_model])
        advice_event = advise.click(generate_advice, inputs=[snapshot, question, use_llm, llm_api_key, llm_base_url, llm_model], outputs=[steps, risk_stage, advice_stage, advice_status, advice_out, trace_out, restart], concurrency_limit=1)
        advice_event.failure(lambda: ("建议生成未完成，请返回检查信息后重试。", gr.update(interactive=True)), outputs=[advice_status, restart])
    return demo


def init():
    STATE.update(risk=None, agent=None, llm_desc="", load_error="")
    try:
        STATE["risk"] = RiskModel(model_dir=MODEL_DIR)
    except (OSError, ImportError, ValueError, KeyError, RuntimeError) as error:
        STATE["load_error"] = f"{type(error).__name__}: {error}"
        return
    client, llm_model, description = make_llm_client()
    STATE["llm_desc"] = description
    STATE["agent"] = DiabetesAgent(STATE["risk"], GuidelineRetriever(folder="knowledge"), client, llm_model, max_steps=8)


def launch(host, port, share):
    build_ui().launch(
        server_name=host, server_port=port, share=share, inbrowser=True,
        theme=gr.themes.Soft(primary_hue="teal", neutral_hue="slate", font=["Microsoft YaHei", "Arial", "sans-serif"]),
        css=Path("web/styles.css").read_text(encoding="utf-8"), footer_links=[]
    )
