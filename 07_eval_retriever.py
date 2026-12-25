import json
from pathlib import Path
from statistics import mean

from agent.agent import BigramGuidelineRetriever, GuidelineRetriever

# 按原文预先指定能直接回答问题的切块。指定年份或文献时，其他版本不算命中。
# 每行依次为问题、是否口语或同义改写、标准相关 ID。
QUERIES = [
    ("平均每天和每周应摄入多少种食物？", False, ["diet2022_01", "hc2019_03", "hc2019_04"]),
    ("血压也高的糖友，炒菜该少放哪些咸味调料？", True, ["dm2024_19"]),
    ("成年人每日食盐和烹调油的推荐摄入量是多少？", False, ["diet2022_05", "hc2019_03"]),
    ("我是糖友，想让饭后血糖升得慢些，主食怎么挑？", True, ["dm2024_16", "hc2019_17"]),
    ("白米饭里能掺什么豆子？一天吃多少全谷物合适？", True, ["diet2022_11"]),
    ("鲜榨果汁能不能顶替吃水果？", True, ["diet2022_03"]),
    ("成年糖尿病患者每周应进行多长时间的中等强度有氧运动？", False, ["dm2024_21", "dm2024_23", "dm2024_24"]),
    ("糖友用哑铃练力量，两次要隔多久？", True, ["dm2024_25"]),
    ("我有糖尿病，坐办公室多久该起身活动一下？", True, ["dm2024_21", "dm2024_27"]),
    ("超重或肥胖的2型糖尿病患者减重目标与长期维持计划", False, ["dm2024_30", "dm2024_31"]),
    ("知道身高和体重，怎么算出自己胖不胖？", True, ["diet2022_08"]),
    ("成人每日平均睡眠时间的建议值是多少？", False, ["hc2019_01", "hc2019_13"]),
    ("经常熬夜睡不够，晚上还老失眠，该怎么办？", True, ["hc2019_13"]),
    ("长期缺觉会不会更容易得糖尿病？", True, ["hc2019_01"]),
    ("空腹血糖、OGTT 2 小时血糖和 HbA1c 的糖尿病诊断阈值", False, ["dm2024_02", "dm2024_03"]),
    ("没什么不舒服，一次测出血糖高就算得了糖尿病吗？", True, ["dm2024_02", "dm2024_03"]),
    ("成年糖尿病高危人群的判定因素有哪些？", False, ["dm2024_10", "hc2019_14"]),
    ("2024版糖尿病指南中，筛查正常者和糖尿病前期人群分别多久复查一次？", False, ["dm2024_11"]),
    ("《健康中国行动》建议糖尿病前期人群多久检测一次血糖？", False, ["hc2019_14", "hc2019_15"]),
    ("防控糖尿病，抽烟喝酒这两个习惯要怎么改？", True, ["dm2024_06", "hc2019_16"])
]
METRICS = ["Hit@1", "Hit@3", "Recall@3", "MRR@5"]


def evaluate_query(retriever, query, relevant):
    results = retriever.search(query, top_k=5)
    ids = [result["id"] for result in results]
    rank = next((i for i, key in enumerate(ids, 1) if key in relevant), None)
    hits = len(set(ids[:3]) & relevant)
    return {
        "top5": [{"id": item["id"], "score": item["score"]} for item in results],
        "first_relevant_rank": rank,
        "Hit@1": int(rank == 1), "Hit@3": int(hits > 0),
        "Recall@3": hits / len(relevant), "MRR@5": 1 / rank if rank else 0
    }


def summarize(rows):
    return {
        name: {metric: mean(row["results"][name][metric] for row in rows) for metric in METRICS}
        for name in methods
    }


def top_three(row, method):
    labels = []
    for item in row["results"][method]["top5"][:3]:
        key = item["id"]
        chunk = chunks[key]
        label = f"{key} {chunk['title']}（PDF 第 {chunk['pages']} 页）"
        labels.append(f"**{label}**" if key in row["relevant_ids"] else label)
    return "<br>".join(f"{i}. {label}" for i, label in enumerate(labels, 1)) or "无匹配"


folder = Path("knowledge")
vector = GuidelineRetriever(folder)
methods = {"Bigram": BigramGuidelineRetriever(folder), "BGE-small-zh": vector}
chunks = {chunk["id"]: chunk for chunk in methods["Bigram"].chunks}
rows = []
for i, (query, paraphrase, keys) in enumerate(QUERIES, 1):
    relevant = set(keys)
    if not relevant or not relevant <= chunks.keys():
        raise ValueError(f"第 {i} 题的相关切块标注与当前知识库不匹配")
    rows.append({
        "id": f"Q{i:02d}", "query": query, "paraphrase": paraphrase, "relevant_ids": keys,
        "results": {name: evaluate_query(retriever, query, relevant) for name, retriever in methods.items()}
    })

oral = [row for row in rows if row["paraphrase"]]
groups = {"all": rows, "paraphrase": oral}
summary = {group: summarize(subset) for group, subset in groups.items()}
improved = [row for row in oral if row["results"]["BGE-small-zh"]["Hit@1"] and not row["results"]["Bigram"]["Hit@1"]]
improved.sort(key=lambda row: row["results"]["Bigram"]["Hit@3"])
regressed = [row for row in oral if row["results"]["Bigram"]["Hit@1"] and not row["results"]["BGE-small-zh"]["Hit@1"]]
examples = improved[:4] + regressed[:1]
meta = json.loads((folder / "index_meta.json").read_bytes())
report = {
    "index": meta, "counts": {group: len(subset) for group, subset in groups.items()},
    "metrics": summary, "case_ids": [row["id"] for row in examples], "queries": rows
}
(folder / "retrieval_eval.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

lines = [
    "# 糖尿病风险评估 Agent 的指南检索对比实验", "",
    f"两种检索方法共用从[三份指南材料](raw/sources.md)中提取的 {len(chunks)} 条切块。评测按材料内容预先构造 {len(rows)} 道问题，其中 {len(oral)} 道采用口语或同义改写。能直接回答问题的切块标为相关，每题可有多个相关切块。限定文献的查询只接受该文献的答案。", "",
    "## 检索效果", "",
    "| 查询集 | 题数 | 方法 | Hit@1 | Hit@3 | Recall@3 | MRR@5 |",
    "| --- | ---: | --- | ---: | ---: | ---: | ---: |"
]
for group, label in [("all", "全量"), ("paraphrase", "口语与同义改写")]:
    for name, scores in summary[group].items():
        values = " | ".join(f"{scores[metric]:.4f}" for metric in METRICS)
        lines.append(f"| {label} | {len(groups[group])} | {name} | {values} |")

lines += ["", "## 结果解读", ""]
for group, label in [("all", "问题"), ("paraphrase", "口语与同义改写问题")]:
    subset = groups[group]
    first = sum(row["results"]["Bigram"]["Hit@1"] for row in subset)
    second = sum(row["results"]["BGE-small-zh"]["Hit@1"] for row in subset)
    top3 = [sum(row["results"][name]["Hit@3"] for row in subset) for name in methods]
    first_hits = f"均首位命中 {first} 题" if first == second else f"分别首位命中 {first} 题和 {second} 题"
    lines += [f"在 {len(subset)} 道{label}中，Bigram 和 BGE-small-zh {first_hits}。将范围扩大到前三位，命中题数分别为 {top3[0]} 和 {top3[1]}。", ""]

misses = [row["id"] for row in rows if all(not result["first_relevant_rank"] for result in row["results"].values())]
if misses:
    lines += [f"两种方法在 {'、'.join(misses)} 的前五位均未返回标准相关切块。问题和标注见文末。", ""]
lines += [
    "Hit@3 只要求检出一个相关切块，Recall@3 还取决于是否找全。同一题中，检出多个相关段落可以提高 Recall@3，但不会再提高 Hit@3。", "",
    "问题由本次建库材料构造，未经过独立临床专家标注。样本量较小，口语子集包含在全量中。结果仅描述这组问题的检索排序，不能推断真实用户总体效果、医学建议质量或风险预测准确率。", "",
    "## 实验方法", "",
    "两种方法均只检索原文 text 字段，不使用标题、来源或标准标注进行打分。分数相同时依照切块原始顺序排列。", "",
    "- Bigram 去掉空白后生成不重复的相邻字符对，按查询字符对被正文覆盖的比例降序排列，排除零分结果。",
    f"- BGE-small-zh 使用 [{meta['model_name']}](https://huggingface.co/{meta['model_name']}/tree/{meta['model_revision']})，以 CLS 向量表示文本。仅查询添加指令“{meta['query_prefix']}”，原文不加前缀。两端做 L2 归一化后，以 {meta['dimension']} 维向量点积排序。", "",
    "每项指标均按查询等权平均。Hit@1 和 Hit@3 分别考察前 1 条和前 3 条中是否至少有 1 条相关。Recall@3 为每题前 3 条中命中的相关切块数除以该题全部相关切块数。MRR@5 为首个相关切块在前 5 条中排名的倒数均值，未命中计 0。", "",
    "## 口语与同义改写案例", "",
    f"口语子集有 {len(improved)} 题仅向量检索首位命中，有 {len(regressed)} 题仅词法检索首位命中。前者优先展示词法前三位未命中的题目，最多列 4 题。后者如有则列首例。粗体表示与预先标注相符的结果。", "",
    "| 问题 | Bigram 前三位 | BGE-small-zh 前三位 |", "| --- | --- | --- |"
]
for row in examples:
    lines.append(f"| {row['id']} {row['query']} | {top_three(row, 'Bigram')} | {top_three(row, 'BGE-small-zh')} |")

lines += [
    "", "## 全部查询、标准标注与首次命中名次", "",
    "表中“未中”表示前五位均无相关结果。[逐题结果](retrieval_eval.json)保留每种方法的前五位切块 ID、得分和指标。", "",
    "| 编号 | 类型 | 查询 | 标准相关切块 | Bigram | BGE-small-zh |", "| --- | --- | --- | --- | ---: | ---: |"
]
for row in rows:
    kind = "改写" if row["paraphrase"] else "常规"
    ranks = " | ".join(str(result["first_relevant_rank"] or "未中") for result in row["results"].values())
    lines.append(f"| {row['id']} | {kind} | {row['query']} | {', '.join(row['relevant_ids'])} | {ranks} |")
(folder / "retrieval_eval.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(json.dumps(summary, indent=2))
