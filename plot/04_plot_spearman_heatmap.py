##########################
# 导入依赖
##########################
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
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
plt.rcParams["figure.figsize"] = (16, 13)
plt.rcParams["figure.dpi"] = 300
plt.rcParams["font.size"] = 14
plt.rcParams["axes.titlesize"] = 16
plt.rcParams["axes.linewidth"] = 1.2
plt.rcParams["xtick.labelsize"] = 13
plt.rcParams["ytick.labelsize"] = 14
plt.rcParams["pdf.fonttype"] = 42

cmap = "coolwarm"
annotation_size = 7
tick_size = 9
tick_rotation = 45

##########################
# 数据处理
##########################
# 保留目标变量和 21 个特征
df = pd.read_csv("data/data.csv", usecols=lambda column: column != "fold_id")
corr = df.corr(method="spearman")
mask = np.triu(np.ones_like(corr, dtype=bool))

##########################
# 绘图
##########################
fig, ax = plt.subplots()
sns.heatmap(
    corr, mask=mask, annot=True, fmt=".2f", cmap=cmap, center=0, vmin=-1, vmax=1,
    square=True, linewidths=0.5, cbar_kws={"shrink": 0.8}, annot_kws={"size": annotation_size}, ax=ax
)
ax.set_title("各变量的 Spearman 秩相关热力图")
plt.setp(ax.get_xticklabels(), rotation=tick_rotation, ha="right", fontsize=tick_size)
plt.setp(ax.get_yticklabels(), rotation=0, fontsize=tick_size)
fig.tight_layout()

##########################
# 保存图片
##########################
Path("plot/figures").mkdir(exist_ok=True)
fig.savefig("plot/figures/spearman_heatmap.pdf", bbox_inches="tight")
plt.close(fig)
