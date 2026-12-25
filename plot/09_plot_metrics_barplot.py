##########################
# 导入依赖
##########################
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

##########################
# 字体与主题
##########################
plt.rcParams["font.family"] = ["DejaVu Sans"]

##########################
# 预定义参数
##########################
plt.rcParams["figure.figsize"] = (13, 6)
plt.rcParams["pdf.fonttype"] = 42

model_colors = {
    "LogReg": "#7f7f7f",
    "RandomForest": "#2ca02c",
    "XGBoost": "#ff7f0e",
    "MLP": "#1f77b4",
    "TabNet": "#9467bd",
    "FT-Transformer": "#d62728"
}
metric_names = ["Accuracy", "Precision", "Recall", "F1", "AUC"]
threshold = 0.5
group_width = 0.8
score_limits = (0.65, 0.86)
value_fontsize = 6
value_offset = 0.003
legend_fontsize = 9

##########################
# 数据处理
##########################
columns = {name: f"pred_{name}" for name in model_colors}
df = pd.read_csv("data/pred_data.csv", usecols=lambda col: col == "Diabetes_binary" or col in columns.values())
y_true = df["Diabetes_binary"]
# 仅比较预测列存在且无缺失的模型
predictions = {name: df[col] for name, col in columns.items() if col in df and df[col].notna().all()}
scores = {}
for name, proba in predictions.items():
    pred = proba >= threshold
    scores[name] = [
        accuracy_score(y_true, pred),
        precision_score(y_true, pred),
        recall_score(y_true, pred),
        f1_score(y_true, pred),
        roc_auc_score(y_true, proba)
    ]

##########################
# 绘图
##########################
fig, ax = plt.subplots()
x = np.arange(len(metric_names))
bar_width = group_width / len(scores)
for i, (name, values) in enumerate(scores.items()):
    offset = (i - (len(scores) - 1) / 2) * bar_width
    bars = ax.bar(x + offset, values, bar_width, label=name, color=model_colors[name], edgecolor="white", linewidth=0.5)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + value_offset, f"{value:.3f}", ha="center", va="bottom", fontsize=value_fontsize, rotation=90)
ax.set_xticks(x, metric_names)
ax.set_ylabel("Score")
ax.set_title("Performance Comparison of Six Models across Five Metrics")
ax.set_ylim(*score_limits)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=len(scores), fontsize=legend_fontsize)
ax.grid(True, axis="y", alpha=0.3)
fig.tight_layout()

##########################
# 保存图片
##########################
Path("plot/figures").mkdir(exist_ok=True)
fig.savefig("plot/figures/metrics_barplot.pdf", bbox_inches="tight")
plt.close(fig)
print("五指标柱状图已保存")
