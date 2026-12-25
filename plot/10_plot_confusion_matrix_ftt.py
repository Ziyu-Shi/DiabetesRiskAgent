##########################
# 导入依赖
##########################
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import confusion_matrix

##########################
# 字体与主题
##########################
plt.rcParams["font.family"] = ["DejaVu Sans"]

##########################
# 预定义参数
##########################
plt.rcParams["figure.figsize"] = (7, 6)
plt.rcParams["pdf.fonttype"] = 42

labels = ["No Diabetes (0)", "Diabetes (1)"]
cell_names = [["TN", "FP"], ["FN", "TP"]]
threshold = 0.5
cmap = "Blues"
colorbar_shrink = 0.8
cell_fontsize = 12

##########################
# 数据处理
##########################
df = pd.read_csv("data/pred_data.csv", usecols=["Diabetes_binary", "pred_FT-Transformer"])
cm = confusion_matrix(df["Diabetes_binary"], df["pred_FT-Transformer"] >= threshold)
cm_norm = cm / cm.sum(axis=1, keepdims=True)

##########################
# 绘图
##########################
fig, ax = plt.subplots()
im = ax.imshow(cm, cmap=cmap)
fig.colorbar(im, ax=ax, shrink=colorbar_shrink).set_label("Count")
ax.set_xticks([0, 1], labels)
ax.set_yticks([0, 1], labels)
ax.set_xlabel("Predicted Label")
ax.set_ylabel("True Label")
ax.set_title("Confusion Matrix - FT-Transformer", pad=12)
text_color_threshold = cm.max() / 2
for i in range(2):
    for j in range(2):
        color = "white" if cm[i, j] > text_color_threshold else "black"
        label = f"{cell_names[i][j]}\n{cm[i, j]:,}\n({cm_norm[i, j]:.1%})"
        ax.text(j, i, label, ha="center", va="center", color=color, fontsize=cell_fontsize)
fig.tight_layout()

##########################
# 保存图片
##########################
Path("plot/figures").mkdir(exist_ok=True)
fig.savefig("plot/figures/confusion_matrix_ftt.pdf", bbox_inches="tight")
plt.close(fig)
tn, fp, fn, tp = cm.ravel()
print(f"混淆矩阵已保存 | 敏感度={tp / (tp + fn):.4f} 特异度={tn / (tn + fp):.4f}")
