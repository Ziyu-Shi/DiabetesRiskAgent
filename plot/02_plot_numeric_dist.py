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
plt.rcParams["figure.figsize"] = (18, 4)
plt.rcParams["figure.dpi"] = 300
plt.rcParams["font.size"] = 14
plt.rcParams["figure.titlesize"] = 16
plt.rcParams["axes.labelsize"] = 17
plt.rcParams["axes.linewidth"] = 1.2
plt.rcParams["xtick.labelsize"] = 13
plt.rcParams["ytick.labelsize"] = 14
plt.rcParams["pdf.fonttype"] = 42

features = ["BMI", "MentHlth", "PhysHlth"]
bins = 30
bar_color = "#8ECFC9"

##########################
# 数据处理
##########################
df = pd.read_csv("data/data.csv", usecols=features)

##########################
# 绘图
##########################
fig, axes = plt.subplots(1, len(features))
for ax, feature in zip(axes, features):
    sns.histplot(df[feature], bins=bins, kde=True, stat="density", color=bar_color, edgecolor="white", linewidth=0.5, ax=ax)
    ax.set_title(f"{feature} 频率分布直方图")
    ax.set_xlabel(feature)
    ax.set_ylabel("频率密度")
fig.suptitle("数值型变量的频率分布")
fig.tight_layout()

##########################
# 保存图片
##########################
Path("plot/figures").mkdir(exist_ok=True)
fig.savefig("plot/figures/numeric_dist.pdf", bbox_inches="tight")
plt.close(fig)
