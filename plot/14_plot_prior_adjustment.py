##########################
# 导入依赖
##########################
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 以脚本路径运行时，将项目根目录加入模块搜索路径
sys.path.insert(0, ".")
from agent.risk_model import LEVELS, MODEL_DIR, RiskModel

##########################
# 字体与主题
##########################
# 英文和数字使用 Arial，中文使用 Microsoft YaHei
plt.rcParams["font.family"] = ["Arial", "Microsoft YaHei"]

##########################
# 预定义参数
##########################
plt.rcParams["figure.figsize"] = (8.8, 4.35)
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["font.size"] = 13
plt.rcParams["axes.labelsize"] = 14
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["axes.titleweight"] = "bold"
plt.rcParams["axes.titlelocation"] = "left"
plt.rcParams["axes.titlepad"] = 12
plt.rcParams["axes.labelpad"] = 6
plt.rcParams["axes.linewidth"] = 1.2
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["legend.fontsize"] = 12.5
plt.rcParams["legend.frameon"] = False

raw_color = "#686868"
adjusted_color = "#0072B2"
reference_color = "#A6A6A6"
bin_count = 10
ticks = [0, 0.25, 0.5, 0.75, 1]
percent_labels = [f"{tick:.0%}" for tick in ticks]

##########################
# 数据处理
##########################
risk = RiskModel(MODEL_DIR)
target_rate = risk.meta["real_prevalence"]
raw_grid = np.linspace(0, 1, 100001)
adjusted_grid = risk.calibrate(raw_grid)
# 两条分档界线对应的原始分数
thresholds = [threshold for threshold, _ in LEVELS[:-1]]
raw_thresholds = np.interp(thresholds, adjusted_grid, raw_grid)

df = pd.read_csv("data/pred_data.csv", usecols=["Diabetes_binary", "pred_FT-Transformer"])
label = df["Diabetes_binary"].to_numpy()
raw = df["pred_FT-Transformer"].to_numpy()
# 对两类样本加权，使加权后的正类占比等于参考患病率
weight = np.where(label == 1, target_rate / label.mean(), (1 - target_rate) / (1 - label.mean()))


def reliability(prob):
    bins = np.minimum((prob * bin_count).astype(int), bin_count - 1)
    total = np.bincount(bins, weights=weight, minlength=bin_count)
    used = total > 0
    predicted = np.bincount(bins, weights=weight * prob, minlength=bin_count)[used] / total[used]
    observed = np.bincount(bins, weights=weight * label, minlength=bin_count)[used] / total[used]
    ece = np.average(np.abs(predicted - observed), weights=total[used])
    return predicted, observed, ece


##########################
# 绘图
##########################
fig, (ax_map, ax_check) = plt.subplots(1, 2, layout="constrained")
fig.get_layout_engine().set(w_pad=0.075)
ax_map.plot(raw_grid, adjusted_grid, color=adjusted_color, linewidth=2.2)
ax_map.scatter(raw_thresholds, thresholds, s=58, color=adjusted_color, edgecolor="white", zorder=3, label="分档界线（演示）")
for raw_threshold, threshold in zip(raw_thresholds, thresholds):
    ax_map.plot([0, raw_threshold, raw_threshold], [threshold, threshold, 0], color=reference_color, linestyle="--", linewidth=1, zorder=0)
    ax_map.annotate(f"{raw_threshold:.2f} → {threshold:.0%}", (raw_threshold, threshold), xytext=(-5, 7), textcoords="offset points", ha="right", fontweight="bold")
ax_map.set_xticks(ticks, [f"{tick:.2f}" for tick in ticks])
ax_map.set_xlabel("模型原始分数")
ax_map.set_ylabel("先验调整概率")
ax_map.set_title("(a) 先验调整映射")

for name, prob, color, marker in [("调整前", raw, raw_color, "s"), ("调整后", risk.calibrate(raw), adjusted_color, "o")]:
    predicted, observed, ece = reliability(prob)
    ax_check.plot(predicted, observed, color=color, marker=marker, markersize=6.5, markeredgecolor="white", linewidth=2, label=f"{name}（ECE {ece:.3f}）")
ax_check.plot([0, 1], [0, 1], color=reference_color, linestyle="--", zorder=0, label="理想情况")
ax_check.set_xticks(ticks, percent_labels)
ax_check.set_xlabel("组内平均估计概率")
ax_check.set_ylabel("加权实际患病比例")
ax_check.set_title("(b) 加权折外检验")

for ax in [ax_map, ax_check]:
    ax.set_yticks(ticks, percent_labels)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_box_aspect(1)
    ax.legend(loc="upper left", handlelength=1.4, handletextpad=0.5, borderaxespad=0.2)

##########################
# 保存图片
##########################
Path("plot/figures").mkdir(exist_ok=True)
fig.savefig("plot/figures/prior_adjustment.pdf")
plt.close(fig)
