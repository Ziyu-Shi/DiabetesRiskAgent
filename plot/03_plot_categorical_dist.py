##########################
# 导入依赖
##########################
import math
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
plt.rcParams["figure.dpi"] = 300
plt.rcParams["font.size"] = 14
plt.rcParams["figure.titlesize"] = 16
plt.rcParams["axes.labelsize"] = 17
plt.rcParams["axes.linewidth"] = 1.2
plt.rcParams["xtick.labelsize"] = 13
plt.rcParams["ytick.labelsize"] = 14
plt.rcParams["pdf.fonttype"] = 42

n_cols = 4
panel_width = 5
panel_height = 3.5
bar_color = "#FFBE7A"

##########################
# 数据处理
##########################
# 排除目标变量、数值特征和交叉验证折号
excluded = {"Diabetes_binary", "BMI", "MentHlth", "PhysHlth", "fold_id"}
df = pd.read_csv("data/data.csv", usecols=lambda column: column not in excluded)
n_rows = math.ceil(len(df.columns) / n_cols)

##########################
# 绘图
##########################
fig = plt.figure(figsize=(panel_width * n_cols, panel_height * n_rows))
for i, feature in enumerate(df.columns, 1):
    ax = fig.add_subplot(n_rows, n_cols, i)
    freq = df[feature].value_counts(normalize=True).sort_index()
    sns.barplot(x=freq.index, y=freq.values, color=bar_color, edgecolor="black", linewidth=0.5, ax=ax)
    ax.set_title(f"{feature} 频率分布")
    ax.set_xlabel(feature)
    ax.set_ylabel("频率")
fig.suptitle("分类型变量的频率分布")
fig.tight_layout()

##########################
# 保存图片
##########################
Path("plot/figures").mkdir(exist_ok=True)
fig.savefig("plot/figures/categorical_dist.pdf", bbox_inches="tight")
plt.close(fig)
