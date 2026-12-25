##########################
# 导入依赖
##########################
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

##########################
# 字体与主题
##########################
plt.rcParams["font.family"] = ["DejaVu Sans"]

##########################
# 预定义参数
##########################
plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["pdf.fonttype"] = 42

bins = 50
alpha = 0.6
negative_color = "#4C72B0"
positive_color = "#C44E52"
edge_width = 0.3
threshold = 0.5

##########################
# 数据处理
##########################
df = pd.read_csv("data/pred_data.csv", usecols=["Diabetes_binary", "pred_FT-Transformer"])
proba_neg = df.loc[df["Diabetes_binary"] == 0, "pred_FT-Transformer"]
proba_pos = df.loc[df["Diabetes_binary"] == 1, "pred_FT-Transformer"]

##########################
# 绘图
##########################
fig, ax = plt.subplots()
ax.hist(proba_neg, bins=bins, alpha=alpha, color=negative_color, density=True, label="Actual: No Diabetes (0)", edgecolor="white", linewidth=edge_width)
ax.hist(proba_pos, bins=bins, alpha=alpha, color=positive_color, density=True, label="Actual: Diabetes (1)", edgecolor="white", linewidth=edge_width)
ax.axvline(threshold, color="black", linestyle="--", label=f"Threshold ({threshold})")
ax.set_xlabel("Predicted Probability of Diabetes (Confidence)")
ax.set_ylabel("Density")
ax.set_title("FT-Transformer Prediction Confidence Distribution by True Label")
ax.legend(loc="upper center")
ax.grid(True, alpha=0.3)
ax.set_xlim(0, 1)
fig.tight_layout()

##########################
# 保存图片
##########################
Path("plot/figures").mkdir(exist_ok=True)
fig.savefig("plot/figures/confidence_distribution.pdf", bbox_inches="tight")
plt.close(fig)
print(f"置信度分布图已保存 | 两组均值差距={proba_pos.mean() - proba_neg.mean():.4f}")
