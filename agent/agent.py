import ipaddress
import json
import os
import socket
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
from urllib.parse import urlsplit

import numpy as np
from huggingface_hub import snapshot_download

from agent.risk_model import AGE_LABELS, EDU_LABELS, GENHLTH_LABELS, INCOME_LABELS

# =====================================================================
# 用户信息 → 中文描述（给大模型看）
# =====================================================================


def _yn(v):
    return "是" if int(v) == 1 else "否"


def describe_profile(p):
    lines = [
        f"性别：{'男' if int(p['Sex']) == 1 else '女'}；年龄段：{AGE_LABELS[int(p['Age']) - 1]}；BMI：{p['BMI']}",
        f"高血压：{_yn(p['HighBP'])}；高胆固醇：{_yn(p['HighChol'])}；近 5 年查过胆固醇：{_yn(p['CholCheck'])}",
        f"中风史：{_yn(p['Stroke'])}；冠心病/心梗史：{_yn(p['HeartDiseaseorAttack'])}；行走困难：{_yn(p['DiffWalk'])}",
        f"吸烟史（一生≥100 支）：{_yn(p['Smoker'])}；近 30 天有运动：{_yn(p['PhysActivity'])}；"
        f"每天吃水果：{_yn(p['Fruits'])}；每天吃蔬菜：{_yn(p['Veggies'])}；大量饮酒：{_yn(p['HvyAlcoholConsump'])}",
        f"自评健康：{GENHLTH_LABELS[int(p['GenHlth']) - 1]}；过去 30 天心理状态不佳 {p['MentHlth']} 天、身体不适 {p['PhysHlth']} 天",
        f"有医疗保险：{_yn(p['AnyHealthcare'])}；过去一年因费用未就医：{_yn(p['NoDocbcCost'])}；"
        f"教育程度：{EDU_LABELS[int(p['Education']) - 1]}；年收入：{INCOME_LABELS[int(p['Income']) - 1]}",
        f"平均每晚睡眠：{p.get('sleep_hours', '未填写')} 小时",
    ]
    labs = [f"{name} {p[k]}{unit}" for k, name, unit in
            [("fasting_glucose", "空腹血糖", " mmol/L"), ("ogtt_2h", "OGTT 2 小时血糖", " mmol/L"), ("hba1c", "糖化血红蛋白", "%")]
            if p.get(k) is not None]
    lines.append("化验结果：" + ("；".join(labs) if labs else "未提供"))
    return "\n".join(lines)


# =====================================================================
# 工具 1：两种检索器只用同一批切块的原文打分
# =====================================================================
MODEL_NAME = "BAAI/bge-small-zh-v1.5"
MODEL_REVISION = "7999e1d3359715c523056ef9478215996d62a620"
MODEL_FILES = [
    "config.json", "config_sentence_transformers.json", "modules.json", "1_Pooling/config.json",
    "sentence_bert_config.json", "model.safetensors", "special_tokens_map.json", "tokenizer.json",
    "tokenizer_config.json", "vocab.txt"
]
KNOWLEDGE_NAME = "Yukiko-Ziyu/DiabetesRiskAgent-knowledge"
KNOWLEDGE_REVISION = "26ea75a060051b1e2c0439fda766e2f7bbbd083d"
KNOWLEDGE_FILES = ["chunks.json", "embeddings.npy", "index_meta.json"]
QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："


def ensure_knowledge_index(folder):
    missing = [name for name in KNOWLEDGE_FILES if not (folder / name).is_file()]
    if not missing:
        return

    # 先下载到 Hub 缓存，防止将自建索引的部分文件与预建版本混用。
    source = Path(snapshot_download(KNOWLEDGE_NAME, repo_type="dataset", revision=KNOWLEDGE_REVISION, allow_patterns=KNOWLEDGE_FILES))
    for name in KNOWLEDGE_FILES:
        if name not in missing and (folder / name).read_bytes() != (source / name).read_bytes():
            raise ValueError(f"本地知识库不完整且 {name} 与预建版本不同，请恢复完整索引或运行 06_build_knowledge_base.py 重新建库。")
    folder.mkdir(parents=True, exist_ok=True)
    for name in missing:
        copyfile(source / name, folder / name)


def load_embedding_model(folder):
    from sentence_transformers import SentenceTransformer

    model_path = Path(folder) / "models" / MODEL_NAME.split("/")[1]
    missing = [name for name in MODEL_FILES if not (model_path / name).is_file()]
    if missing:
        snapshot_download(MODEL_NAME, revision=MODEL_REVISION, allow_patterns=missing, local_dir=model_path)
    return SentenceTransformer(str(model_path), device="cpu", local_files_only=True)


class BigramGuidelineRetriever:
    def __init__(self, folder):
        path = Path(folder)
        self.chunks = json.loads((path / "chunks.json" if path.is_dir() else path).read_bytes())
        self.bigrams = [self._bigrams(chunk["text"]) for chunk in self.chunks]

    @staticmethod
    def _bigrams(s):
        s = "".join(s.split())
        return {s[i:i + 2] for i in range(len(s) - 1)}

    def search(self, query, top_k):
        q = self._bigrams(query)
        if not q or top_k <= 0:
            return []
        scored = []
        for chunk, bigrams in zip(self.chunks, self.bigrams):
            score = len(q & bigrams) / len(q)
            if score > 0:
                scored.append((score, chunk))
        scored.sort(key=lambda x: -x[0])
        return [{**chunk, "score": round(score, 3)} for score, chunk in scored[:top_k]]


class GuidelineRetriever:
    def __init__(self, folder):
        folder = Path(folder)
        ensure_knowledge_index(folder)
        meta = json.loads((folder / "index_meta.json").read_bytes())
        data = (folder / "chunks.json").read_bytes()
        self.chunks = json.loads(data)
        self.embeddings = np.load(folder / "embeddings.npy")
        if meta["chunks_sha256"] != sha256(data).hexdigest() or self.embeddings.shape != (len(self.chunks), 512):
            raise ValueError("切块与向量索引不匹配，请重新运行 06_build_knowledge_base.py")
        if (meta["model_name"], meta["model_revision"], meta["query_prefix"]) != (MODEL_NAME, MODEL_REVISION, QUERY_PREFIX):
            raise ValueError("检索模型或指令与建库配置不一致，请重新运行 06_build_knowledge_base.py")
        self.model = load_embedding_model(folder)

    def search(self, query, top_k):
        if not query.strip() or top_k <= 0:
            return []
        vector = self.model.encode(QUERY_PREFIX + query, normalize_embeddings=True, show_progress_bar=False)
        scores = self.embeddings @ vector
        indices = np.argsort(-scores, kind="stable")[:top_k]
        return [{**self.chunks[i], "score": scores[i].item()} for i in indices]


# =====================================================================
# 工具 2：《中国糖尿病防治指南（2024版）》PDF 第 5 页表 2、表 3 及诊断正文
# =====================================================================
def check_glucose(p):
    out = {}
    if p.get("fasting_glucose") is not None:
        v = p["fasting_glucose"]
        if v < 3.9:
            status = "血糖偏低（低于正常参考下限 3.9 mmol/L，需注意低血糖风险，建议结合症状及时处理或就医）"
        elif v < 6.1:
            status = "正常"
        elif v < 7.0:
            status = "处于空腹血糖受损范围，需结合 OGTT 等检查评估糖尿病前期"
        else:
            status = "达到糖尿病诊断阈值"
        out["空腹血糖"] = f"{v} mmol/L：{status}"
    if p.get("ogtt_2h") is not None:
        v = p["ogtt_2h"]
        out["OGTT 2 小时血糖"] = f"{v} mmol/L：" + ("正常" if v < 7.8 else "处于糖耐量减低范围，需结合空腹血糖评估糖尿病前期" if v < 11.1 else "达到糖尿病诊断阈值")
    if p.get("hba1c") is not None:
        v = p["hba1c"]
        out["糖化血红蛋白"] = f"{v}%：" + ("未达到诊断阈值" if v < 6.5 else "达到糖尿病诊断阈值")
    if not out:
        return {"result": "用户没有提供血糖或糖化血红蛋白数据"}
    out["note"] = "依据《中国糖尿病防治指南（2024版）》第 5 页逐项提示，不能据此确诊。无典型症状时需同一时间两项或不同时间两次检测达到诊断切点（不含随机血糖）。结果不一致时应复查达到诊断切点的指标，由医生确认。"
    return out


# =====================================================================
# 工具说明书（大模型靠 description 决定调用哪个工具）
# 用户的健康数据由程序直接交给工具，不让大模型当参数传，避免抄错数字
# =====================================================================
TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "predict_risk",
        "description": "读取本次健康信息已完成的 FT-Transformer 风险预测结果，不重新计算。返回的是模型估计和演示风险分档，不是诊断或未来发病概率。",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "explain_risk",
        "description": "解释模型的判断：返回模型关注的指标（attention）和替换单项输入后的模型输出变化（what_if）；这些结果不代表因果关系或干预效果。",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "check_glucose",
        "description": "当用户提供了空腹血糖、OGTT 2 小时血糖或糖化血红蛋白时，按指南阈值判断其所处范围。",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "search_guideline",
        "description": "检索膳食指南、健康中国行动和糖尿病指南中的内容，作为饮食、运动、睡眠等建议的依据。可多次调用。",
        "parameters": {"type": "object",
                       "properties": {"query": {"type": "string", "description": "检索关键词，例如“高血压 饮食”“睡眠”“超重 减重”"}},
                       "required": ["query"]}}},
]

SYSTEM_PROMPT = """你是“糖尿病风险评估与生活方式建议”助手，服务对象是普通用户。
工作规则：
1. 对话中已提供本次 predict_risk 的真实工具结果，直接使用它，再调用 explain_risk 了解模型关注的指标。不要自行估算、修改概率。
2. 用户提供了空腹血糖、OGTT 或糖化血红蛋白时，调用 check_glucose。
3. 给出饮食、运动、睡眠建议之前，针对该用户的具体情况（如高血压、超重、缺乏运动、睡眠不足）调用 search_guideline 检索依据，可以多次检索。
4. 报告风险时使用 calibrated_probability，将其称为“经先验调整的模型估计”，不要报告 raw_probability。先验调整不等于经过临床校准；这是基于 BRFSS 横断面调查的模型输出，不是未来患病概率。风险分档为演示设置。
5. attention 只代表模型关注的指标，不代表病因；what_if 只比较替换输入后的输出，不得称为生活方式改变能带来的实际风险下降。既往高血压、高胆固醇等诊断史不会因控制指标而消失。
6. 建议必须针对这个用户，不要泛泛而谈；引用检索到的内容时，在句末用括号注明来源。
7. 你不能做诊断。风险较高或血糖达到诊断阈值时，明确建议尽快就医检查。
8. 如果用户的问题与健康无关，礼貌说明你只能回答糖尿病风险与生活方式相关的问题。

回答使用 Markdown，600 字以内，按以下小标题组织：
### 风险结论
### 需要重点关注的指标
### 饮食建议
### 运动建议
### 睡眠建议
### 就医提示
最后一行写：> 本结果仅供健康参考，不能替代医生诊断。"""


LLM_PRESETS = {
    "DeepSeek": {"base_url": "https://api.deepseek.com", "model": "deepseek-chat"},
    "通义千问 (DashScope)": {"base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1", "model": "qwen-plus"},
    "智谱 GLM": {"base_url": "https://open.bigmodel.cn/api/paas/v4", "model": "glm-4-plus"},
    "OpenAI": {"base_url": "https://api.openai.com/v1", "model": "gpt-4o-mini"},
    "自定义 OpenAI 兼容接口": {"base_url": "", "model": ""}
}


def _is_public_ip(raw_ip):
    ip = ipaddress.ip_address(raw_ip)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip.is_global


def validate_base_url(base_url):
    """校验网页端输入的模型接口地址，仅允许 HTTPS 公网地址以防内网探测。"""
    url = base_url.strip()
    if not url:
        raise ValueError("请填写模型接口地址（Base URL）。")
    parsed = urlsplit(url)
    host = (parsed.hostname or "").rstrip(".").lower()
    if parsed.scheme != "https" or not host or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("接口地址必须是完整的 https:// 地址，且不能包含认证信息、查询参数或片段。")
    if host == "localhost" or host.endswith((".localhost", ".local", ".internal")):
        raise ValueError("出于安全限制，不允许使用本机或内网域名作为接口地址。")
    try:
        is_public = _is_public_ip(host)
    except ValueError:
        if "." not in host:
            raise ValueError("请输入合法的公网域名接口地址。")
        try:
            infos = socket.getaddrinfo(host, parsed.port or 443, type=socket.SOCK_STREAM)
        except socket.gaierror:
            return url.rstrip("/")
        for info in infos:
            if not _is_public_ip(info[4][0]):
                raise ValueError("接口地址解析到了非公网 IP，已拒绝连接。")
        return url.rstrip("/")
    if not is_public:
        raise ValueError("出于安全限制，不允许使用本机或私网 IP 作为接口地址。")
    return url.rstrip("/")


def create_llm_client(api_key, base_url, model):
    """按单次请求参数创建临时大模型客户端；密钥不会出现在返回说明中。"""
    key = api_key.strip()
    model_name = model.strip()
    if not key:
        raise ValueError("请填写 API Key。")
    if not model_name:
        raise ValueError("请填写模型名称。")
    validated_url = validate_base_url(base_url)
    try:
        from openai import OpenAI
    except ImportError as error:
        raise RuntimeError("未安装 openai 库（pip install openai）") from error
    client = OpenAI(api_key=key, base_url=validated_url, timeout=60, max_retries=1)
    return client, model_name, f"{model_name}（{validated_url}）"


def make_llm_client():
    """读取环境变量创建大模型客户端。返回 (client, 模型名, 说明)；没有配置时 client 为 None。"""
    key = os.environ.get("LLM_API_KEY") or os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        return None, None, "未设置环境变量 LLM_API_KEY"
    try:
        from openai import OpenAI
    except ImportError:
        return None, None, "未安装 openai 库（pip install openai）"
    base_url = os.environ.get("LLM_BASE_URL", "https://api.deepseek.com")
    model = os.environ.get("LLM_MODEL", "deepseek-chat")
    client = OpenAI(api_key=key, base_url=base_url, timeout=60, max_retries=1)
    return client, model, f"{model}（{base_url}）"


# =====================================================================
# Agent 本体
# =====================================================================
class DiabetesAgent:
    def __init__(self, risk_model, retriever, client, llm_model, max_steps):
        self.risk = risk_model
        self.retriever = retriever
        self.client = client
        self.llm_model = llm_model
        self.max_steps = max_steps

    def call_tool(self, name, args, profile, assessment):
        if name == "predict_risk":
            return assessment
        if name == "explain_risk":
            return self.risk.explain(profile, top_k=5)
        if name == "check_glucose":
            return check_glucose(profile)
        if name == "search_guideline":
            return {"results": self.retriever.search(args.get("query", ""), top_k=args.get("top_k", 3))}
        return {"error": f"没有名为 {name} 的工具"}

    def run(self, profile, question, use_llm, assessment, client, llm_model):
        """基于已完成的本次预测生成建议，逐步产出工具事件和最终回答；不修改实例默认客户端。"""
        active_client = client if client is not None else self.client
        active_model = llm_model if llm_model else self.llm_model
        if use_llm and active_client is not None and active_model:
            from openai import APIError

            try:
                yield from self._run_llm(profile, question, assessment, active_client, active_model)
                return
            except APIError as e:
                yield {"type": "fallback", "message": f"大模型服务暂不可用（{type(e).__name__}），已切换到离线指南建议"}
        yield from self._run_workflow(profile, question, assessment)

    # ---------- 在线：大模型自己决定调用哪些工具 ----------
    def _run_llm(self, profile, question, assessment, client, llm_model):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT + "\n\n应用已执行本次 predict_risk，真实结果如下：\n" + json.dumps(assessment, ensure_ascii=False)},
            {"role": "user", "content": f"用户的健康信息：\n{describe_profile(profile)}\n\n用户的问题：{question}"}
        ]
        yield {"type": "tool", "name": "predict_risk", "args": {}, "result": assessment}
        for _ in range(self.max_steps):
            msg = client.chat.completions.create(model=llm_model, messages=messages, tools=TOOL_SCHEMAS).choices[0].message
            if not msg.tool_calls:  # 不再调用工具，说明大模型准备好回答了
                yield {"type": "final", "answer": msg.content or "", "mode": "llm"}
                return

            assistant = {"role": "assistant", "content": msg.content or "",
                         "tool_calls": [{"id": tc.id, "type": "function",
                                         "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                                        for tc in msg.tool_calls]}
            # 部分模型（如 DeepSeek 的思考模式）要求把思考内容原样传回
            reasoning = getattr(msg, "reasoning_content", None)
            if reasoning is not None:
                assistant["reasoning_content"] = reasoning
            messages.append(assistant)

            for tc in msg.tool_calls:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                    if not isinstance(args, dict):
                        raise ValueError("工具参数必须是 JSON 对象")
                    result = self.call_tool(tc.function.name, args, profile, assessment)
                except (json.JSONDecodeError, KeyError, TypeError, ValueError) as e:
                    args, result = {}, {"error": str(e)}
                yield {"type": "tool", "name": tc.function.name, "args": args, "result": result}
                messages.append({"role": "tool", "tool_call_id": tc.id,
                                 "content": json.dumps(result, ensure_ascii=False)})

        # 步数用完：不再提供工具，要求它直接总结
        msg = client.chat.completions.create(model=llm_model, messages=messages).choices[0].message
        yield {"type": "final", "answer": msg.content or "", "mode": "llm"}

    # ---------- 离线：固定工作流 + 模板 ----------
    @staticmethod
    def _workflow_queries(p):
        qs = ["日常饮食怎么用全谷物和杂豆搭配主食？"]
        if float(p["BMI"]) >= 24:
            qs.append("超重 肥胖 减重 BMI")
        if int(p["HighBP"]):
            qs.append("少盐少油控糖限酒，成人每天的食盐和烹调油摄入量")
        if int(p["HighChol"]):
            qs.append("胆固醇偏高 血脂 饮食")
        if not int(p["Fruits"]) or not int(p["Veggies"]):
            qs.append("蔬菜 水果")
        qs.append("身体活动量多少为宜，如何减少久坐？")
        if int(p["HvyAlcoholConsump"]):
            qs.append("成年人怎样减少饮酒和含糖饮料的摄入量？")
        if int(p["Smoker"]):
            qs.append("糖尿病一级预防如何控制体重、限盐、戒烟、限酒？")
        qs.append("成年人如何保证睡眠时间、保持作息规律并改善睡眠？")
        return qs

    def _run_workflow(self, profile, question, assessment):
        results = {}
        for name in ["predict_risk", "explain_risk", "check_glucose"]:
            r = self.call_tool(name, {}, profile, assessment)
            results[name] = r
            yield {"type": "tool", "name": name, "args": {}, "result": r}

        docs, seen = [], set()
        level = results["predict_risk"]["level"]
        queries = self._workflow_queries(profile)
        if level != "低风险":
            queries.insert(0, "糖尿病前期 高风险 预防")
        for q in queries:
            r = self.call_tool("search_guideline", {"query": q, "top_k": 1}, profile, assessment)
            yield {"type": "tool", "name": "search_guideline", "args": {"query": q}, "result": r}
            for d in r["results"]:
                if d["text"] not in seen:
                    seen.add(d["text"])
                    docs.append(d)

        yield {"type": "final", "answer": compose_offline_advice(profile, results, docs), "mode": "workflow"}


def compose_offline_advice(profile, results, docs):
    risk, exp, glu = results["predict_risk"], results["explain_risk"], results["check_glucose"]
    out = ["### 风险结论",
           f"本次经先验调整的模型估计为 **{risk['calibrated_probability'] * 100:.1f}%**，"
           f"属于 **{risk['level']}** 演示分档。该结果基于 BRFSS 调查数据，不代表确诊或未来发病概率。", "",
           "### 模型重点关注的指标"]
    out += [f"- {a['name']}（你的值：{a['value']}）" for a in exp["attention_top"][:4]]

    better = [w for w in exp["what_if"] if w["delta"] < -0.001]
    if better:
        out += ["", "### 单项输入变化模拟"]
        out += [f"- 将 {w['feature']} 的输入由 {w['from']} 改为 {w['to']}：模型估计由 {w['risk_before'] * 100:.1f}% 变为 {w['risk_after'] * 100:.1f}%"
                for w in better[:3]]
        out.append("这些数值仅比较模型输出，不代表干预效果；控制指标也不等于消除既往诊断史。")

    if "result" not in glu:
        out += ["", "### 化验结果解读"] + [f"- {k}：{v}" for k, v in glu.items() if k != "note"] + [f"- {glu['note']}"]

    out += ["", "### 生活方式建议（检索自指南知识库）"]
    for d in docs:
        pages = f"，PDF 第 {d['pages']} 页" if "pages" in d else ""
        out.append(f"- {d['text']}（{d['source']}{pages}）")

    out += ["", "### 就医提示"]
    low_glucose = "血糖偏低" in glu.get("空腹血糖", "")
    high_glucose = any("诊断阈值" in str(v) and "未达到" not in str(v) for v in glu.values())
    if low_glucose:
        out.append("- 空腹血糖偏低，需警惕低血糖。若当前血糖偏低且意识清醒、能安全吞咽，请立即补充含糖食物或饮料，随后复测血糖并尽快就医。若意识不清或无法吞咽，请勿喂食喂水，立即拨打 120。")
    if high_glucose or risk["level"] == "较高风险":
        out.append("- 你的结果提示风险较高，建议尽快到医院内分泌科检查空腹血糖、糖化血红蛋白或做 OGTT。")
    elif not low_glucose:
        out.append("- 建议定期体检，关注血糖、血压和血脂的变化。")
    out += ["", "*（离线工作流：本回答未调用大模型，由固定流程调用工具后按模板生成）*", "",
            "> 本结果仅供健康参考，不能替代医生诊断。"]
    return "\n".join(out)
