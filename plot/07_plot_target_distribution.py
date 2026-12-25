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
plt.rcParams["figure.figsize"] = (12, 5)
plt.rcParams["figure.dpi"] = 300
plt.rcParams["font.size"] = 14
plt.rcParams["figure.titlesize"] = 16
plt.rcParams["axes.labelsize"] = 17
plt.rcParams["axes.linewidth"] = 1.2
plt.rcParams["xtick.labelsize"] = 13
plt.rcParams["ytick.labelsize"] = 14
plt.rcParams["pdf.fonttype"] = 42

target = "Diabetes_binary"
labels = ["无糖尿病 (0)", "糖尿病 (1)"]
colors = ["#74add1", "#d62728"]
count_fontsize = 12
start_angle = 90

##########################
# 数据处理
##########################
counts = pd.read_csv("data/data.csv", usecols=[target])[target].value_counts().sort_index()

##########################
# 绘图
##########################
fig, axes = plt.subplots(1, 2)
axes[0].bar(labels, counts, color=colors, edgecolor="black", linewidth=0.5)
for i, count in enumerate(counts):
    axes[0].text(i, count, f"{count:,}", ha="center", va="bottom", fontsize=count_fontsize)
axes[0].set_ylabel("样本数")
axes[0].set_title("目标变量样本数量分布")
axes[1].pie(counts, labels=labels, autopct="%1.1f%%", colors=colors, startangle=start_angle, wedgeprops={"edgecolor": "white", "linewidth": 1})
axes[1].set_title("目标变量占比分布")
fig.suptitle("目标变量的分布")
fig.tight_layout()

##########################
# 保存图片
##########################
Path("plot/figures").mkdir(exist_ok=True)
fig.savefig("plot/figures/target_distribution.pdf", bbox_inches="tight")
plt.close(fig)
