##########################
# 导入依赖
##########################
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

##########################
# 字体与主题
##########################
# 英文和数字使用 Arial，中文使用 Microsoft YaHei
plt.rcParams["font.family"] = ["Arial", "Microsoft YaHei"]

##########################
# 预定义参数
##########################
plt.rcParams["figure.figsize"] = (7.2, 3.95)
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["font.size"] = 12

sources = {
    "diabetes_guideline_2024.pdf": "糖尿病防治指南",
    "healthy_china_2019_2030.pdf": "健康中国行动",
    "dietary_guidelines_2022.pdf": "膳食指南"
}
count_cmap = LinearSegmentedColormap.from_list("counts", ["white", "#94C8E6"])

##########################
# 数据处理
##########################
chunks = pd.DataFrame(json.loads(Path("knowledge/chunks.json").read_bytes()))
counts = pd.crosstab(chunks["topic"], chunks["pdf_file"])[list(sources)]
# 水平条形图自下而上排列，升序排序后切块最多的主题位于顶部
counts = counts.loc[counts.sum(axis=1).sort_values(kind="stable").index]
totals = counts.sum(axis=1)

##########################
# 绘图
##########################
fig, (ax_counts, ax_totals) = plt.subplots(1, 2, sharey=True, width_ratios=[2.4, 1], layout="constrained")
y = np.arange(len(counts)) + 0.5
header_y = len(counts) + 0.85

ax_counts.pcolormesh(counts, cmap=count_cmap, vmin=0, edgecolors="white", linewidth=2)
ax_counts.set_xlim(-0.95, len(sources))
ax_counts.set_ylim(0, len(counts) + 1.65)
ax_counts.text(-0.95, header_y, "主题", va="center", fontweight="bold")
for row, topic in zip(y, counts.index):
    ax_counts.text(-0.95, row, topic, va="center")
for col, (source, name) in enumerate(sources.items()):
    ax_counts.text(col + 0.5, header_y + 0.33, name, ha="center", va="center", fontweight="bold")
    ax_counts.text(col + 0.5, header_y - 0.33, f"{counts[source].sum()} 条", ha="center", va="center", color="#555555")
    for row, count in zip(y, counts[source]):
        ax_counts.text(col + 0.5, row, count, ha="center", va="center", color="black" if count else "#737373")

ax_totals.text(0, header_y, "合计", va="center", fontweight="bold")
bars = ax_totals.barh(y, totals, height=0.38, color="#0072B2")
ax_totals.bar_label(bars, padding=5, fontweight="bold")
ax_totals.set_xlim(0, totals.max() * 1.18)
for ax in [ax_counts, ax_totals]:
    ax.axhline(len(counts) + 0.1, color="#CCCCCC", linewidth=0.8)
    ax.set_axis_off()

##########################
# 保存图片
##########################
Path("plot/figures").mkdir(exist_ok=True)
fig.savefig("plot/figures/rag_corpus_topics.pdf")
plt.close(fig)
