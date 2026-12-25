##########################
# 导入依赖
##########################
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

##########################
# 字体与主题
##########################
plt.rcParams["font.family"] = ["DejaVu Sans"]

##########################
# 预定义参数
##########################
plt.rcParams["figure.figsize"] = (8, 7)
plt.rcParams["pdf.fonttype"] = 42

model_colors = {
    "LogReg": "#7f7f7f",
    "RandomForest": "#2ca02c",
    "XGBoost": "#ff7f0e",
    "MLP": "#1f77b4",
    "TabNet": "#9467bd",
    "FT-Transformer": "#d62728"
}
main_linewidth = 2.8
baseline_linewidth = 1.8
random_linewidth = 1
grid_alpha = 0.3

##########################
# 数据处理
##########################
columns = {name: f"pred_{name}" for name in model_colors}
df = pd.read_csv("data/pred_data.csv", usecols=lambda col: col == "Diabetes_binary" or col in columns.values())
y_true = df["Diabetes_binary"]
# 仅比较预测列存在且无缺失的模型
predictions = {name: df[col] for name, col in columns.items() if col in df and df[col].notna().all()}
auc = {name: roc_auc_score(y_true, proba) for name, proba in predictions.items()}

##########################
# 绘图
##########################
fig, ax = plt.subplots()
for name in sorted(auc, key=auc.get, reverse=True):
    fpr, tpr, _ = roc_curve(y_true, predictions[name])
    linewidth = main_linewidth if name == "FT-Transformer" else baseline_linewidth
    ax.plot(fpr, tpr, color=model_colors[name], linewidth=linewidth, label=f"{name} (AUC = {auc[name]:.4f})")
ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=random_linewidth, label="Random (AUC = 0.5)")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curves of Six Models (5-Fold CV)")
ax.legend(loc="lower right")
ax.grid(True, alpha=grid_alpha)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1.02)
fig.tight_layout()

##########################
# 保存图片
##########################
Path("plot/figures").mkdir(exist_ok=True)
fig.savefig("plot/figures/roc_comparison.pdf", bbox_inches="tight")
plt.close(fig)
print("ROC 对比图已保存")
