##########################
# 导入依赖
##########################
import json
from pathlib import Path

import matplotlib.pyplot as plt

##########################
# 字体与主题
##########################
plt.rcParams["font.family"] = ["Arial", "Microsoft YaHei"]

##########################
# 预定义参数
##########################
plt.rcParams["figure.figsize"] = (7.2, 2.6)
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["font.size"] = 11
plt.rcParams["axes.titlesize"] = 12
plt.rcParams["axes.titleweight"] = "bold"

groups = {"all": "(a) 全部查询", "paraphrase": "(b) 口语与同义改写子集"}
metrics = ["Hit@1", "Hit@3", "Recall@3", "MRR@5"]
positive_color = "#0072B2"
tie_color = "#666666"

##########################
# 数据处理
##########################
evaluation = json.loads(Path("knowledge/retrieval_eval.json").read_bytes())
# 先用未舍入的两组得分相减，标注时再保留四位小数
differences = {}
for group in groups:
    scores = evaluation["metrics"][group]
    differences[group] = [scores["BGE-small-zh"][metric] - scores["Bigram"][metric] for metric in metrics]

##########################
# 绘图
##########################
fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, layout="constrained")
fig.get_layout_engine().set(wspace=0.06)
for ax, (group, title) in zip(axes, groups.items()):
    ax.set_title(f"{title}（{evaluation['counts'][group]} 题）", loc="left", pad=9)
    ax.spines[:].set_visible(False)
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=5)
    ax.set_xticks([0, 0.05, 0.10], ["0", "0.05", "0.10"])
    ax.set_yticks(range(len(metrics)), metrics)
    ax.set_xlim(-0.005, 0.14)
    ax.set_ylim(len(metrics) - 0.5, -0.5)
    ax.axvline(0, color="#999999", linewidth=1, zorder=0)
    for tick in [0.05, 0.10]:
        ax.axvline(tick, color="#E5E5E5", linewidth=0.8, zorder=0)
    for y, value in enumerate(differences[group]):
        ax.hlines(y, 0, value, color=positive_color, linewidth=2, alpha=0.55)
        ax.scatter(value, y, s=48, color=tie_color if value == 0 else positive_color, zorder=3)
        ax.text(1, y, f"{value:+.4f}" if value else "0.0000", transform=ax.get_yaxis_transform(), ha="right", va="center")
fig.supxlabel("检索得分差值（BGE-small-zh − Bigram）", fontsize=11)

##########################
# 保存图片
##########################
Path("plot/figures").mkdir(exist_ok=True)
fig.savefig("plot/figures/retrieval_comparison.pdf")
plt.close(fig)
