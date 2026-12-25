"""基线模型的五折交叉验证训练与评估。

读取带 fold_id 的数据,在分层五折交叉验证下训练五种基线模型
(逻辑回归、随机森林、XGBoost、MLP、TabNet),记录各模型的 out-of-fold
预测概率并写入 data/pred_data.csv,最后汇总五折平均性能指标。
"""

import torch
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from model import LogisticRegression, MLPModel
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from pytorch_tabnet.tab_model import TabNetClassifier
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
# 读取数据(已含 fold_id),类别特征整数编码
# ============================================================
df = pd.read_csv("data/data.csv")
# 分类特征 = 除数值特征、目标变量、fold_id 及预测列外的所有列
CAT_FEATURES = [c for c in df.columns
                if c not in NUM_FEATURES + [TARGET, "fold_id"]
                and not c.startswith("pred_")]

# 类别特征编码为从 0 开始的连续整数(供 TabNet 等使用)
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
# 预先为每个基线模型创建 out-of-fold 预测列
# ============================================================
model_names = ["LogReg", "RandomForest", "XGBoost", "MLP", "TabNet"]
for m in model_names:
    df[f"pred_{m}"] = np.nan          # 存放各样本作为测试折时的预测概率

all_results = {m: [] for m in model_names}   # 存放每折的指标结果

# ============================================================
# 五折交叉验证主循环
# ============================================================
for k in range(5):
    print(f"\n========== Fold {k} ==========")
    train_df = df[df["fold_id"] != k]    # 四折作训练
    test_df = df[df["fold_id"] == k]     # 一折作测试
    test_idx = test_df.index             # 该折测试样本的行索引

    y_train = train_df[TARGET].values
    y_test = test_df[TARGET].values

    # 防泄露标准化:scaler 仅在训练折拟合,再应用于训练/测试折
    scaler = StandardScaler().fit(train_df[NUM_FEATURES])
    Xtr_num = scaler.transform(train_df[NUM_FEATURES])
    Xte_num = scaler.transform(test_df[NUM_FEATURES])
    Xtr_cat = train_df[CAT_FEATURES].values
    Xte_cat = test_df[CAT_FEATURES].values

    # 全特征矩阵(数值标准化 + 类别编码 拼接),供所有基线模型使用
    Xtr_full = np.hstack([Xtr_num, Xtr_cat])
    Xte_full = np.hstack([Xte_num, Xte_cat])

    # ---- 逻辑回归(手写)----
    lr = LogisticRegression(learning_rate=0.1, n_iters=1000, lambda_l2=0.1)
    lr.fit(Xtr_full, y_train)
    p = lr.predict_proba(Xte_full)
    all_results["LogReg"].append(compute_metrics(y_test, p))
    df.loc[test_idx, "pred_LogReg"] = p

    # ---- 随机森林 ----
    rf = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42)
    rf.fit(Xtr_full, y_train)
    p = rf.predict_proba(Xte_full)[:, 1]
    all_results["RandomForest"].append(compute_metrics(y_test, p))
    df.loc[test_idx, "pred_RandomForest"] = p

    # ---- XGBoost ----
    xgb = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                        subsample=0.8, colsample_bytree=0.8,
                        eval_metric="logloss", n_jobs=-1, random_state=42)
    xgb.fit(Xtr_full, y_train)
    p = xgb.predict_proba(Xte_full)[:, 1]
    all_results["XGBoost"].append(compute_metrics(y_test, p))
    df.loc[test_idx, "pred_XGBoost"] = p

    # ---- MLP(手写)----
    mlp = MLPModel(n_features=Xtr_full.shape[1], hidden_dims=(128, 64),
                   dropout=0.2, n_epochs=50, batch_size=256)
    mlp.fit(Xtr_full, y_train)
    p = mlp.predict_proba(Xte_full)
    all_results["MLP"].append(compute_metrics(y_test, p))
    df.loc[test_idx, "pred_MLP"] = p

    # ---- TabNet ----
    tabnet = TabNetClassifier(seed=42, verbose=0)
    tabnet.fit(Xtr_full, y_train,
               eval_set=[(Xte_full, y_test)], eval_metric=["auc"],
               max_epochs=50, patience=10, batch_size=1024)
    p = tabnet.predict_proba(Xte_full)[:, 1]
    all_results["TabNet"].append(compute_metrics(y_test, p))
    df.loc[test_idx, "pred_TabNet"] = p

    print(f"Fold {k} 完成")

# 写回带预测列的数据
df.to_csv("data/pred_data.csv", index=False)

# ============================================================
# 汇总五折平均结果
# ============================================================
metric_cols = ["Accuracy", "Precision", "Recall", "F1", "AUC"]
summary = pd.DataFrame({
    m: {col: np.mean([fold[col] for fold in all_results[m]]) for col in metric_cols}
    for m in model_names
}).T
print("\n========== 五折交叉验证平均结果 ==========")
print(summary.round(4).to_string())
