import torch
import numpy as np
import pandas as pd
from model import FTTransformerModel
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score)

# ============================================================
# 全局配置
# ============================================================
TARGET = "Diabetes_binary"
NUM_FEATURES = ["BMI", "MentHlth", "PhysHlth"]

np.random.seed(42)
torch.manual_seed(42)

# ============================================================
# 读取数据(已含 fold_id 与基线预测列),类别特征整数编码
# ============================================================
df = pd.read_csv("data/pred_data.csv")
# 分类特征 = 除数值特征、目标变量、fold_id 及预测列外的所有列
CAT_FEATURES = [c for c in df.columns
                if c not in NUM_FEATURES + [TARGET, "fold_id"]
                and not c.startswith("pred_")]

# 类别特征编码为从 0 开始的连续整数(FT-Transformer 的嵌入层要求)
for c in CAT_FEATURES:
    df[c] = df[c].astype("category").cat.codes
cat_cardinalities = [int(df[c].max()) + 1 for c in CAT_FEATURES]


# ============================================================
# 评估指标计算函数
# ============================================================
def compute_metrics(y_true, y_proba, threshold: float = 0.5) -> dict:
    """计算二分类的五项评价指标。

    Parameters
    ----------
    y_true : array-like
        真实标签(0/1)。
    y_proba : array-like
        预测为正类(患病)的概率。
    threshold : float, optional
        将概率转为类别标签的阈值,默认 0.5。

    Returns
    -------
    dict
        包含 Accuracy、Precision、Recall、F1、AUC 五项指标的字典。
    """
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "Accuracy":  accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred),
        "Recall":    recall_score(y_true, y_pred),
        "F1":        f1_score(y_true, y_pred),
        "AUC":       roc_auc_score(y_true, y_proba),
    }


# ============================================================
# 预先创建 FT-Transformer 的 out-of-fold 预测列
# ============================================================
df["pred_FT-Transformer"] = np.nan          # 存放各样本作为测试折时的预测概率
all_results = {"FT-Transformer": []}        # 存放每折的指标结果

# ============================================================
# 五折交叉验证主循环
# ============================================================
for k in range(5):
    print(f"========== Fold {k} ==========")
    train_df = df[df["fold_id"] != k]    # 四折作训练
    test_df = df[df["fold_id"] == k]     # 一折作测试
    test_idx = test_df.index             # 该折测试样本的行索引

    y_train = train_df[TARGET].values
    y_test = test_df[TARGET].values

    # 防泄露标准化:scaler 仅在训练折拟合,再应用于训练/测试折
    scaler = StandardScaler().fit(train_df[NUM_FEATURES])
    Xtr_num = scaler.transform(train_df[NUM_FEATURES])
    Xte_num = scaler.transform(test_df[NUM_FEATURES])
    # 类别特征(FT-Transformer 要求数值与类别分开输入)
    Xtr_cat = train_df[CAT_FEATURES].values
    Xte_cat = test_df[CAT_FEATURES].values

    # 训练 FT-Transformer(超参数为调优后的最终设置)
    ftt = FTTransformerModel(n_num_features=len(NUM_FEATURES),
                             cat_cardinalities=cat_cardinalities,
                             d_token=48, n_blocks=2, n_heads=8, dropout=0.3,
                             weight_decay=1e-4, lr=3e-4, n_epochs=100,
                             batch_size=256, warmup_epochs=10,
                             patience=15, val_ratio=0.05)
    ftt.fit(Xtr_num, Xtr_cat, y_train)

    p_test = ftt.predict_proba(Xte_num, Xte_cat)
    all_results["FT-Transformer"].append(compute_metrics(y_test, p_test))
    df.loc[test_idx, "pred_FT-Transformer"] = p_test

    print(f"Fold {k} 完成")

# 写回带预测列的数据
df.to_csv("data/pred_data.csv", index=False)

# ============================================================
# 汇总五折平均结果
# ============================================================
metric_cols = ["Accuracy", "Precision", "Recall", "F1", "AUC"]
summary = pd.DataFrame({
    "FT-Transformer": {col: np.mean([fold[col] for fold in all_results["FT-Transformer"]])
                       for col in metric_cols}
}).T
print("\n========== 五折交叉验证平均结果 ==========")
print(summary.round(4).to_string())