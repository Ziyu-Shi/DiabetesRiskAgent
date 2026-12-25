##########################
# 导入依赖
##########################
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

##########################
# 字体与主题
##########################
sns.set_style("white")
plt.rcParams["font.family"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

##########################
# 预定义参数
##########################
plt.rcParams["figure.figsize"] = (18, 8)
plt.rcParams["figure.dpi"] = 300
plt.rcParams["font.size"] = 14
plt.rcParams["figure.titlesize"] = 16
plt.rcParams["axes.labelsize"] = 17
plt.rcParams["axes.linewidth"] = 1.2
plt.rcParams["xtick.labelsize"] = 13
plt.rcParams["ytick.labelsize"] = 14
plt.rcParams["pdf.fonttype"] = 42

target = "Diabetes_binary"
features = ["HighBP", "HighChol", "GenHlth", "DiffWalk", "HeartDiseaseorAttack", "Age"]
bar_color = "#ff7f0e"
reference_color = "gray"
reference_width = 1

##########################
# 数据处理
##########################
df = pd.read_csv("data/data.csv", usecols=[target, *features])
overall_rate = df[target].mean()

##########################
# 绘图
##########################
fig, axes = plt.subplots(2, 3)
for ax, feature in zip(axes.flat, features):
    rate = df.groupby(feature)[target].mean()
    sns.barplot(x=rate.index, y=rate.values, color=bar_color, edgecolor="black", linewidth=0.5, ax=ax)
    ax.set_title(f"不同 {feature} 取值下的患病率")
    ax.set_xlabel(feature)
    ax.set_ylabel("患病率")
    ax.set_ylim(0, 1)
    ax.axhline(overall_rate, color=reference_color, linestyle="--", linewidth=reference_width)
fig.suptitle("关键分类特征在不同取值下的患病率")
fig.tight_layout()

##########################
# 保存图片
##########################
Path("plot/figures").mkdir(exist_ok=True)
fig.savefig("plot/figures/catfeature_diabetes_rate.pdf", bbox_inches="tight")
plt.close(fig)
