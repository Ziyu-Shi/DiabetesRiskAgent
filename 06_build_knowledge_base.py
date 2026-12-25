import json
import re
from datetime import datetime
from hashlib import sha256
from pathlib import Path

import numpy as np
import pdfplumber
from pdfplumber.utils import cluster_objects

from agent.agent import MODEL_NAME, MODEL_REVISION, QUERY_PREFIX, load_embedding_model


def diet_chunks(pdf):
    source = "中国营养学会《中国居民膳食指南（2022）》"
    for page in pdf.pages[:2]:
        text = page.crop((0, 50, page.width, 780)).extract_text()
        text = text[text.index("准则一 " if page.page_number == 1 else "准则五 "):]
        text = re.sub(r"(?<=\d) (?=\d)", "", text)
        # 第七、八条较短，同属食物选购与用餐实践，合并并保留两个标题。
        for block in re.split(r"\n(?=准则[一二三四五六七])", text):
            section, title = block.splitlines()[0].split(" ", 1)
            if section == "准则七":
                section = "准则七、八"
                title += "；公筷分餐，杜绝浪费"
            body = re.sub(r"\n(?!准则|核心推荐|●)", "", block).replace("● ", "")
            topic = "运动锻炼" if section == "准则二" else "合理膳食"
            yield topic, title, body, f"{source}平衡膳食八准则 {section}", str(page.page_number)

    # 第 3、4 页的正文右界约为 549 pt。仅拼接靠近右界且未完句的折行，保留每一行表格。
    def article(page, start):
        lines = page.crop((0, 50, page.width, 730)).extract_text_lines(y_tolerance=7, return_chars=False)
        text = "".join(line["text"] + ("" if line["x1"] > 535 and not line["text"].endswith("。") else "\n") for line in lines)
        return text[text.index(start):].replace("【实践应用】\n", "").strip()

    weight, activity = re.split(r"\n(?=（四）)", article(pdf.pages[2], "（一）"))
    author = f"{source}配套科普文章 准则二，常翠青（北京大学第三医院运动医学研究所）"
    yield "体重管理", "成年人 BMI 计算与体重分类", weight, author, "3"
    yield "运动锻炼", "成年人身体活动量与快走 6000 步的等效活动时间", activity, author, "3"

    produce, grains = re.split(r"\n(?=（五）)", article(pdf.pages[3], "蔬菜水果、全谷物"))
    author = f"{source}配套科普文章 准则三，杨月欣（中国疾控中心营养与健康所）、田粟（河北医科大学）"
    yield "合理膳食", "蔬果摄入与蔬菜烹饪", produce, author, "4"
    yield "合理膳食", "全谷物和杂豆与主食搭配、坚果摄入", grains, author, "4"

    # 第 5 页表 2 以横线分行，按列界恢复跨行单元格，7 pt 容差保留维生素下标。
    page = pdf.pages[4]
    intro = page.crop((0, 170, page.width, 258)).extract_text()
    table = page.crop((46, 258, 549.3, 577)).extract_table({"vertical_strategy": "explicit", "explicit_vertical_lines": [46, 158, 549.3], "text_y_tolerance": 7})
    rows = [" ".join(row).replace("\n", "") for row in table]
    author = f"{source}配套科普文章 准则七，王竹（中国疾控中心营养与健康所）、余焕玲（首都医科大学公共卫生学院）"
    yield "合理膳食", "谷薯、杂豆、蔬菜与水果的主要营养素", "\n".join([intro, *rows[:5]]), author, "5"
    yield "合理膳食", "优质蛋白质来源及大豆、坚果与油的主要营养素", "\n".join([intro.splitlines()[-1], rows[0], *rows[5:]]), author, "5"
    yield "合理膳食", "外卖及在外就餐的点餐技巧", page.crop((0, 580, page.width, 730)).extract_text(), author, "5"


def diabetes_chunks(pdf):
    # 版心坐标以 PDF 页顶为起点，单位为 pt。中西文字形的上缘错开，按文字矩阵的基线聚行。
    def area(number, column, start, end):
        page = pdf.pages[number - 1]
        chars = [c for c in page.chars if (c["x0"] < page.width / 2) == (column == "左")
                 and start <= page.height - c["matrix"][5] < end and ord(c["text"]) < 0xF0000]
        lines = []
        for row in cluster_objects(chars, lambda c: page.height - c["matrix"][5], 5):
            # 第 5 页表 2、3 的各单元格以大空隙分隔。字符按中心点排序，避免窄字母与全角括号错位。
            row.sort(key=lambda c: c["x0"] + c["x1"])
            line = "".join((" ｜ " if i and c["x0"] - row[i - 1]["x1"] > 20 else "") + c["text"] for i, c in enumerate(row))
            line = line.strip()
            if re.match(r"^(?:[一二三]、|（[一二三四五六七八]）)", line) or line.endswith(("（A）", "（B）")):
                line += "\n"
            lines.append(line)
        if number == 5 and column == "左" and start in (268, 416):
            if start == 268:
                lines[2:4] = [" ｜ ".join(lines[2:4])]
            return "\n" + "\n".join(lines) + "\n"
        # 这些选区的首行或末行同时包含下一主题、用药等内容，按原文句界取舍。
        if (number, column, start) in ((20, "左", 254), (20, "右", 395)):
            lines[-1] = lines[-1][:lines[-1].index("。") + 1]
        if (number, column, start) in ((20, "左", 380), (28, "右", 647)):
            lines[0] = lines[0][lines[0].index("。") + 1:]
        return "".join(lines)

    def chapter(topic, name, passages):
        source = "《中国糖尿病防治指南（2024版）》" + name
        for title, regions in passages:
            text = "".join(area(*region) for region in regions)
            text = re.sub(r"［[\d， ⁃]+］", "", text).strip()
            text = re.sub(r"(?<=。)(?=\d+\.|（[一二三四五六七八]）|三、)", "\n", text)
            pages = "-".join(dict.fromkeys(str(region[0]) for region in regions))
            yield topic, title, text, source, pages

    yield from chapter("血糖诊断", "第二章 糖尿病的诊断与分型", [
        ("糖代谢状态分类与空腹血糖参考下限（表 2）", [(4, "右", 742, 775), (5, "左", 214, 262), (5, "左", 268, 369), (5, "左", 370, 412)]),
        ("典型症状、糖尿病诊断阈值与复查条件（表 3）", [(5, "左", 416, 531), (5, "左", 532, 586)]),
        ("糖尿病诊断标准与不同指标结果不一致时的确认", [(5, "左", 609, 775), (5, "右", 78, 157)]),
        ("OGTT 和 HbA1c 检测注意事项", [(5, "右", 159, 425)]),
        ("人群筛查与应激后血糖复查", [(5, "右", 426, 630)])
    ])
    yield from chapter("糖尿病预防", "第三章 糖尿病的三级预防", [
        ("一级预防中的合理膳食、运动、戒烟与限酒", [(7, "左", 276, 400), (7, "左", 658, 755)]),
        ("糖尿病前期的体重、饮食与运动干预目标", [(7, "右", 647, 775), (8, "左", 78, 157)])
    ])
    yield from chapter("血糖筛查", "第三章 糖尿病的三级预防", [
        ("高危人群筛查与首次筛查的年龄及频率", [(8, "左", 380, 613)]),
        ("高危人群的筛查方法、OGTT 指征与风险评分", [(8, "左", 615, 775)])
    ])
    yield from chapter("血糖筛查", "第四章 糖尿病的筛查和评估", [
        ("成年糖尿病高危人群的判定因素", [(9, "左", 549, 775), (9, "右", 78, 110)]),
        ("高危人群的两点法筛查与正常、糖尿病前期复查间隔", [(9, "左", 368, 383), (9, "左", 469, 548), (9, "右", 205, 268)])
    ])
    # 第 18 页栏底为跨栏表 8，正文从左栏接到右栏。第 19 页排除胰岛素剂量与用药章节。
    yield from chapter("医学营养治疗", "第七章 糖尿病医学营养治疗", [
        ("个体化医学营养治疗与营养风险评估", [(17, "右", 740, 775), (18, "左", 263, 425)]),
        ("营养治疗的目标与个体化饮食计划", [(18, "左", 86, 245), (18, "左", 426, 554)]),
        ("总能量控制与理想体重", [(18, "左", 556, 652), (18, "右", 78, 206)]),
        ("脂肪供能比、饱和脂肪酸与胆固醇摄入", [(18, "右", 207, 413)]),
        ("碳水化合物、低 GI 食物和全谷类选择", [(18, "右", 414, 652)]),
        ("膳食纤维、糖和甜味剂", [(19, "左", 127, 253)]),
        ("不同肾功能情况下的蛋白质摄入", [(19, "左", 254, 379)]),
        ("饮酒与低血糖风险、高血压患者的限盐要求", [(19, "左", 380, 552)]),
        ("膳食模式选择与营养教育", [(19, "左", 678, 775), (19, "右", 78, 111), (19, "右", 287, 398)])
    ])
    yield from chapter("运动治疗", "第八章 糖尿病的运动治疗", [
        ("有氧运动、抗阻练习及减少静坐", [(19, "右", 448, 740)]),
        ("运动前健康评估、血糖水平与运动禁忌", [(19, "右", 742, 775), (20, "左", 78, 253)]),
        ("有氧运动的频率、强度与循序渐进", [(20, "左", 254, 394)]),
        ("中高强度运动举例与心肺耐力", [(20, "左", 380, 551)]),
        ("抗阻训练的频率、间隔与肌群练习", [(20, "左", 552, 710)]),
        ("柔韧性练习与平衡训练", [(20, "左", 711, 775), (20, "右", 78, 174)]),
        ("打断久坐与个体化运动安全", [(20, "右", 175, 394)]),
        ("运动前热身、运动后整理与低血糖防范", [(20, "右", 395, 584)]),
        ("运动中补水及足部、视网膜与环境安全", [(20, "右", 757, 775), (21, "左", 78, 241)])
    ])
    # 第 28 页左栏的流程图和第 29 页后续药物、手术章节均不在选区内。
    yield from chapter("体重管理", "第十章 2型糖尿病患者的体重管理", [
        ("超重或肥胖患者的减重与代谢获益", [(28, "右", 351, 414), (28, "右", 647, 756)]),
        ("生活方式干预、减重目标与长期维持", [(29, "左", 111, 316)])
    ])


def healthy_china_chunks(pdf):
    source = "《健康中国行动（2019—2030年）》"
    # 第 39 项的两个年份共用一个目标值单元格，保留表头以区分基期和目标。
    header, row, note = pdf.pages[13].extract_table()[:3]
    indicator = (
        f"{header[0]}：{row[0]}；{header[1]}：{row[1]}；{header[2]}：{row[2]}；{header[3]}：{row[3]}；"
        f"{header[4]}、{header[5]}：{row[4]}；{header[6]}：{row[6]}。{note[2]}"
    )
    yield "睡眠作息", "成人睡眠时长目标与长期睡眠不足风险", indicator.replace("\n", ""), source + "二、主要指标 第39项", "14"

    # 正文单栏，每页最后一行是印刷页码。用原文首尾定位，跨页时先接合被分页打断的句子。
    texts = {n: "".join(pdf.pages[n - 1].extract_text().rsplit("\n", 1)[0].split()) for n in (29, 30, 31, 32, 33, 34, 35, 36, 37, 43, 44, 96, 97)}

    diet = source + "三、重大行动（二）合理膳食行动"
    exercise = source + "三、重大行动（三）全民健身行动"
    sleep = source + "三、重大行动（五）心理健康促进行动"
    diabetes = source + "三、重大行动（十四）糖尿病防治行动"
    for section, topic, title, pages, *spans in [
        (diet, "合理膳食", "高盐、高糖、高脂饮食与慢病风险", "29-30", ("高盐、高糖、高脂", "冠心病等疾病的患病风险。")),
        (diet, "体重管理", "油盐糖和蔬果摄入量、成人 BMI 与腰围目标", "30", ("提倡人均每日食盐", "女性小于80cm。")),
        (diet, "合理膳食", "一般人群膳食多样化与饮水", "30-31", ("对于一般人群。", "乳母不应饮酒。")),
        (diet, "体重管理", "超重与肥胖成人的 BMI 分界和饮食控制", "31", ("对于超重（", "七八分饱即可。")),
        (diet, "合理膳食", "家庭备餐与限量盐勺、限量油壶的使用", "32", ("对于家庭。", "饮食文化。"), ("推广使用健康", "指导家庭正确使用。")),
        (diet, "合理膳食", "低钠盐慎用人群和盐油用量控制", "32-33", ("鼓励生产、销售低钠盐", "低糖食品专柜。")),
        (exercise, "运动锻炼", "身体活动与慢性病预防", "34-35", ("生命在于运动", "促进社会和谐。")),
        (exercise, "运动锻炼", "减少久坐、运动前评估与每周运动量", "36", ("了解运动对健康的益处", "科学运动避免运动风险。"), ("动则有益", "75分钟高强度身体活动。")),
        (exercise, "运动锻炼", "每日步数、运动环节与力量练习", "36", ("日常生活中要尽量多动", "易操作的健身器材。")),
        (exercise, "运动锻炼", "老年人肌肉力量和平衡锻炼", "36", ("老年人运动有助于", "调整运动量。")),
        (exercise, "运动锻炼", "特殊人群运动与单纯性肥胖患者的运动减重", "36-37", ("特殊人群，如孕妇", "相结合来减低体重。")),
        (sleep, "睡眠作息", "成人睡眠时长、规律作息与睡眠问题处理", "43-44", ("提倡成人每日平均睡眠时间", "应用于临床诊疗活动中。"), ("重视睡眠健康。", "服用药物需遵医嘱。")),
        (diabetes, "血糖筛查", "40 岁起血糖检测、糖尿病高危因素与糖尿病前期", "96", ("提倡40岁及以上人群", "餐后2小时血糖。"), ("全面了解糖尿病知识", "属于糖尿病的极高危人群。")),
        (diabetes, "糖尿病预防", "糖尿病前期的半年复查、减重及生活方式干预", "96-97", ("糖尿病前期人群可通过饮食控制", "保持在150分钟/周。")),
        (diabetes, "血糖诊断", "糖尿病典型症状、血糖阈值与戒烟限酒", "97", ("糖尿病患者加强健康管理。", "定期进行并发症检查。")),
        (diabetes, "合理膳食", "糖尿病患者的低 GI 主食、蔬果搭配与少油少盐", "97", ("注重膳食营养。", "最后吃主食。")),
        (diabetes, "运动锻炼", "糖尿病患者的运动频次、项目与安全", "97", ("科学运动。糖尿病患者要遵守", "不宜采取运动疗法。"))
    ]:
        text = "".join(texts[int(p)] for p in pages.split("-"))
        parts = []
        for start, end in spans:
            left = text.index(start)
            parts.append(text[left:text.index(end, left) + len(end)])
        yield topic, title, "\n".join(parts), section, pages


folder = Path("knowledge")
chunks = []
for prefix, filename, extract in [
    ("diet2022", "dietary_guidelines_2022.pdf", diet_chunks),
    ("dm2024", "diabetes_guideline_2024.pdf", diabetes_chunks),
    ("hc2019", "healthy_china_2019_2030.pdf", healthy_china_chunks)
]:
    with pdfplumber.open(folder / "raw" / filename) as pdf:
        for i, (topic, title, text, source, pages) in enumerate(extract(pdf), 1):
            chunks.append({
                "id": f"{prefix}_{i:02d}", "topic": topic, "title": title, "text": text,
                "source": source, "pdf_file": filename, "pages": pages
            })

# 仅对原文编码，章节、标题、作者及页码不参与两种检索器的排序。
model = load_embedding_model(folder)
texts = [chunk["text"] for chunk in chunks]
embeddings = model.encode(texts, batch_size=8, normalize_embeddings=True)
if embeddings.shape != (len(chunks), 512) or embeddings.dtype != np.float32 or not np.allclose(np.linalg.norm(embeddings, axis=1), 1):
    raise ValueError("BGE 输出应为每条切块一个 512 维 float32 单位向量")

data = json.dumps(chunks, ensure_ascii=False, indent=2).encode("utf-8")
meta = {
    "model_name": MODEL_NAME, "model_revision": MODEL_REVISION,
    "dimension": embeddings.shape[1], "chunk_count": len(chunks), "dtype": str(embeddings.dtype),
    "query_prefix": QUERY_PREFIX, "passage_prefix": "", "normalized": True,
    "chunks_sha256": sha256(data).hexdigest(), "built_at": datetime.now().astimezone().isoformat(timespec="seconds")
}
(folder / "chunks.json").write_bytes(data)
np.save(folder / "embeddings.npy", embeddings)
(folder / "index_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"已建立 {len(chunks)} 条切块的索引，向量形状为 {embeddings.shape}。")
