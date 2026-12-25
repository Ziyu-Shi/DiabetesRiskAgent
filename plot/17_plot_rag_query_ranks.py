##########################
# 导入依赖
##########################
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

##########################
# 字体与主题
##########################
# 英文和数字使用 Arial，中文使用 Microsoft YaHei
plt.rcParams["font.family"] = ["Arial", "Microsoft YaHei"]

##########################
# 预定义参数
##########################
plt.rcParams["figure.figsize"] = (7.2, 6.4)
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["font.size"] = 12
plt.rcParams["legend.frameon"] = False

query_groups = {False: "常规题", True: "口语与同义改写题"}
symbols = {"Bigram": ("s", "#0072B2"), "BGE-small-zh": ("o", "#E69F00"), "同名次": ("D", "#707070")}
short_labels = {
    "Q01": "食物种类数", "Q02": "高血压少放调料", "Q03": "盐油推荐量", "Q04": "控糖选主食", "Q05": "米饭掺杂豆",
    "Q06": "果汁替代水果", "Q07": "有氧运动时长", "Q08": "哑铃训练间隔", "Q09": "久坐后起身", "Q10": "减重目标",
    "Q11": "判断胖瘦", "Q12": "睡眠时长", "Q13": "熬夜与失眠", "Q14": "缺觉与糖尿病", "Q15": "诊断阈值",
    "Q16": "单次血糖偏高", "Q17": "高危人群判定", "Q18": "复查间隔", "Q19": "前期检测频率", "Q20": "戒烟限酒"
}
miss_position = 5.85

##########################
# 数据处理
##########################
evaluation = json.loads(Path("knowledge/retrieval_eval.json").read_bytes())
queries = {group: [q for q in evaluation["queries"] if q["paraphrase"] == group] for group in query_groups}

##########################
# 绘图
##########################
fig, ax = plt.subplots(layout="constrained")
ax.set_axis_off()
ax.set_xlim(-1.7, 6.3)
y = 0
for group, title in query_groups.items():
    count = len(queries[group])
    ax.text(-1.7, y, f"{title}（{count} 题）", va="center", weight="bold")
    for rank in range(1, 6):
        ax.text(rank, y, rank, ha="center", va="center", weight="bold")
    ax.text(miss_position, y, "未命中", ha="center", va="center", weight="bold")
    ax.vlines(range(1, 6), y + 0.5, y + count + 0.5, color="#E5E5E5", linewidth=0.8, zorder=0)
    ax.add_patch(Rectangle((miss_position - 0.45, y + 0.5), 0.9, count, color="#F5F5F5", linewidth=0))
    for query in queries[group]:
        y += 1
        query_id = query["id"]
        bigram = query["results"]["Bigram"]["first_relevant_rank"]
        bge = query["results"]["BGE-small-zh"]["first_relevant_rank"]
        ax.text(-1.7, y, query_id, color="#666666", va="center")
        ax.text(-1.18, y, short_labels[query_id], va="center", weight="bold" if bigram != bge else "normal")
        if bigram is None and bge is None:
            ax.text(miss_position, y, "×", fontsize=16, ha="center", va="center")
        elif bigram == bge:
            marker, color = symbols["同名次"]
            ax.plot(bigram, y, marker=marker, color=color, markersize=5)
        else:
            # 未命中单列展示，不视为第 6 名
            positions = {"Bigram": bigram or miss_position, "BGE-small-zh": bge or miss_position}
            ax.hlines(y, positions["Bigram"], positions["BGE-small-zh"], color="#A6A6A6", linewidth=1.3)
            for method, x in positions.items():
                marker, color = symbols[method]
                ax.plot(x, y, marker=marker, color=color, markersize=7)
    y += 1.7
ax.set_ylim(y - 1.15, -0.6)
handles = [Line2D([], [], marker=marker, color=color, linestyle="none", label=name) for name, (marker, color) in symbols.items()]
fig.legend(handles=handles, loc="outside upper center", ncols=3, handlelength=1, handletextpad=0.4)

##########################
# 保存图片
##########################
Path("plot/figures").mkdir(exist_ok=True)
fig.savefig("plot/figures/rag_query_ranks.pdf")
plt.close(fig)
