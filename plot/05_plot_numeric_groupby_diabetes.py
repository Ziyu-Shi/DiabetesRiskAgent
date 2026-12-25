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

target = "Diabetes_binary"
features = ["BMI", "MentHlth", "PhysHlth"]
group_colors = ["#74add1", "#d62728"]
box_width = 0.5
outlier_size = 2
median_fontsize = 11

##########################
# 数据处理
##########################
df = pd.read_csv("data/data.csv", usecols=[target, *features])
medians = df.groupby(target)[features].median()

##########################
# 绘图
##########################
fig, axes = plt.subplots(1, len(features))
for ax, feature in zip(axes, features):
    sns.boxplot(
        data=df, x=target, y=feature, hue=target, palette=group_colors,
        width=box_width, linewidth=1.2, fliersize=outlier_size, legend=False, ax=ax
    )
    ax.set_title(f"{feature} 在两组中的分布")
    ax.set_xlabel("是否患病 (0=否, 1=是)")
    ax.set_ylabel(feature)
    for position, median in enumerate(medians[feature]):
        ax.text(position, median, f"{median:.0f}", ha="center", va="bottom", fontsize=median_fontsize, fontweight="bold", color="black")
fig.suptitle("数值型特征在患病与未患病两组中的分布对比")
fig.tight_layout()

##########################
# 保存图片
##########################
Path("plot/figures").mkdir(exist_ok=True)
fig.savefig("plot/figures/numeric_groupby_diabetes.pdf", bbox_inches="tight")
plt.close(fig)
