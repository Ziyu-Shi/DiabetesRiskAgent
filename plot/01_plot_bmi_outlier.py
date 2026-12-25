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
plt.rcParams["figure.figsize"] = (6, 4)
plt.rcParams["figure.dpi"] = 300
plt.rcParams["font.size"] = 14
plt.rcParams["axes.labelsize"] = 17
plt.rcParams["axes.linewidth"] = 1.2
plt.rcParams["xtick.labelsize"] = 13
plt.rcParams["ytick.labelsize"] = 14
plt.rcParams["pdf.fonttype"] = 42

box_color = "#8ECFC9"
box_width = 0.35
outlier_color = "#FF6B6B"
outlier_size = 45

##########################
# 数据处理
##########################
# 在去重前按 1.5 倍四分位距识别 BMI 异常值
bmi = pd.read_csv("data/raw_data.csv", usecols=["BMI"])["BMI"]
q1, q3 = bmi.quantile([0.25, 0.75])
iqr = q3 - q1
outliers = bmi[(bmi < q1 - 1.5 * iqr) | (bmi > q3 + 1.5 * iqr)]

##########################
# 绘图
##########################
fig, ax = plt.subplots()
sns.boxplot(y=bmi, color=box_color, width=box_width, linewidth=1.5, fliersize=0, ax=ax)
ax.scatter([0] * len(outliers), outliers, color=outlier_color, edgecolor="black", linewidth=0.6, s=outlier_size, zorder=3)
ax.set_title("BMI 异常值检测箱线图")
ax.set_ylabel("BMI")
fig.tight_layout()

##########################
# 保存图片
##########################
Path("plot/figures").mkdir(exist_ok=True)
fig.savefig("plot/figures/bmi_outlier.pdf", bbox_inches="tight")
plt.close(fig)
