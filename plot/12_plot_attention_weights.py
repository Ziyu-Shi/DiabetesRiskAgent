##########################
# 导入依赖
##########################
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 以脚本路径运行时，将项目根目录加入模块搜索路径
sys.path.insert(0, ".")
from agent.risk_model import MODEL_DIR, RiskModel

##########################
# 字体与主题
##########################
plt.rcParams["font.family"] = ["DejaVu Sans"]

##########################
# 预定义参数
##########################
plt.rcParams["figure.figsize"] = (10, 8)
plt.rcParams["pdf.fonttype"] = 42

bar_color = "#5B8DB8"
edge_color = "white"
grid_alpha = 0.3

##########################
# 数据处理
##########################
# 加载部署权重，按 meta.json 中的特征顺序、标准化参数和类别表编码
risk = RiskModel(MODEL_DIR)
df = pd.read_csv("data/data.csv", usecols=risk.features)
X_num = (df[risk.num_features].to_numpy() - risk.mean) / risk.scale
X_cat = np.column_stack([pd.Categorical(df[c], categories=risk.meta["categories"][c]).codes for c in risk.cat_features])
if (X_cat < 0).any():
    raise ValueError("分类特征中存在缺失值或 saved_model/meta.json 未收录的类别")

# get_attention 返回最后一层 [CLS] 对各特征的批均值，按实际批大小加权
attention = np.zeros(len(risk.features))
batch_size = risk.ftt.batch_size
for start in range(0, len(df), batch_size):
    batch = slice(start, start + batch_size)
    attention += risk.ftt.get_attention(X_num[batch], X_cat[batch]) * len(X_num[batch])
attention /= len(df)
order = np.argsort(attention)[::-1]

##########################
# 绘图
##########################
fig, ax = plt.subplots()
ax.barh([risk.features[i] for i in order], attention[order], color=bar_color, edgecolor=edge_color)
ax.invert_yaxis()
ax.set_xlabel("Average Attention Weight from [CLS]")
ax.set_title("FT-Transformer Feature Attention")
ax.grid(True, axis="x", alpha=grid_alpha)
fig.tight_layout()

##########################
# 保存图片
##########################
Path("plot/figures").mkdir(exist_ok=True)
fig.savefig("plot/figures/attention_weights.pdf", bbox_inches="tight")
plt.close(fig)
