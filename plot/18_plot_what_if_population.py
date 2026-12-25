##########################
# 导入依赖
##########################
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

# 以脚本路径运行时，将项目根目录加入模块搜索路径
sys.path.insert(0, ".")
from agent.risk_model import MODEL_DIR, WHAT_IF, RiskModel

##########################
# 字体与主题
##########################
# 英文和数字使用 Arial，中文使用 Microsoft YaHei
plt.rcParams["font.family"] = ["Arial", "Microsoft YaHei"]

##########################
# 预定义参数
##########################
plt.rcParams["figure.figsize"] = (7.2, 3.9)
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["font.size"] = 12
plt.rcParams["legend.frameon"] = False

decrease_color = "#0072B2"
increase_color = "#E69F00"
batch_size = 2048
outer_percentiles = [5, 95]
inner_percentiles = [25, 75]
name_x, count_x, median_x = -62, -34, 31

##########################
# 数据处理
##########################
risk = RiskModel(MODEL_DIR)


def predict_adjusted(data):
    X_num = (data[risk.num_features].to_numpy() - risk.mean) / risk.scale
    X_cat = np.column_stack([pd.Categorical(data[c], categories=risk.meta["categories"][c]).codes for c in risk.cat_features])
    raw = np.concatenate([risk.ftt.predict_proba(X_num[i:i + batch_size], X_cat[i:i + batch_size]) for i in range(0, len(data), batch_size)])
    return risk.calibrate(raw)


# 每次只替换一项输入，且只计算该项尚未达标的样本
df = pd.read_csv("data/data.csv", usecols=risk.features)
baseline = predict_adjusted(df)
rows = []
for feature, description, change in WHAT_IF:
    new_values = df[feature].map(change)
    changed = new_values != df[feature]
    delta = (predict_adjusted(df[changed].assign(**{feature: new_values[changed]})) - baseline[changed]) * 100
    rows.append((description, len(delta), np.median(delta), np.percentile(delta, inner_percentiles), np.percentile(delta, outer_percentiles)))
rows.sort(key=lambda row: row[2])

##########################
# 绘图
##########################
fig, ax = plt.subplots(layout="constrained")
ax.spines[:].set_visible(False)
ax.set_yticks([])
ax.set_xticks(range(-30, 21, 10))
ax.tick_params(axis="x", length=0, pad=6, colors="#555555")
ax.set_xlim(name_x, median_x)
ax.set_ylim(len(rows) - 0.5, -1.5)

# 各列共用同一行坐标，样本数和中位数右对齐
ax.text(name_x, -1, "替换项目", va="center", weight="bold")
ax.text(count_x, -1, "样本数", ha="right", va="center", weight="bold")
ax.text(-5, -1, "先验调整概率的变化（百分点）", ha="center", va="center", weight="bold")
ax.text(median_x, -1, "中位数", ha="right", va="center", weight="bold")
ax.axhline(-0.5, color="#D9D9D9", linewidth=0.8)
ax.vlines([-30, -20, -10, 10, 20], -0.5, len(rows) - 0.5, color="#EAEAEA", linewidth=0.8, zorder=0)
ax.vlines(0, -0.5, len(rows) - 0.5, color="#707070", linewidth=1.1, zorder=0)

for y, (description, count, median, inner, outer) in enumerate(rows):
    color = decrease_color if median < 0 else increase_color
    ax.text(name_x, y, description, va="center")
    ax.text(count_x, y, f"{count:,}", ha="right", va="center", color="#555555")
    ax.hlines(y, *outer, color=color, linewidth=1.6, alpha=0.8)
    ax.hlines(y, *inner, color=color, linewidth=8, alpha=0.4)
    ax.scatter(median, y, s=48, color=color, zorder=3)
    ax.text(median_x, y, f"{median:+.2f}".replace("-", "−"), ha="right", va="center", weight="bold")

handles = [
    Line2D([], [], marker="o", color="#333333", linestyle="none", label="中位数"),
    Line2D([], [], color="#AAAAAA", linewidth=8, solid_capstyle="butt", label="P25–P75"),
    Line2D([], [], color="#707070", linewidth=1.6, label="P5–P95")
]
fig.legend(handles=handles, loc="outside upper center", ncols=3, handlelength=1.5, handletextpad=0.5)

##########################
# 保存图片
##########################
Path("plot/figures").mkdir(exist_ok=True)
fig.savefig("plot/figures/what_if_population.pdf")
plt.close(fig)
