import pandas as pd
from sklearn.model_selection import StratifiedKFold

# ============================================================
# 读取数据
# ============================================================
df = pd.read_csv("data/data.csv")

# ============================================================
# 分层五折划分:为每条样本分配 fold_id(0~4)
# ============================================================
# shuffle=True 先打乱,random_state=42 固定随机种子保证可复现
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
df["fold_id"] = -1
for fold, (_, test_idx) in enumerate(skf.split(df, df["Diabetes_binary"])):
    df.loc[test_idx, "fold_id"] = fold   # 该折作为测试集的样本标记为当前折号

# ============================================================
# 写回原文件(新增 fold_id 列)
# ============================================================
df.to_csv("data/data.csv", index=False)