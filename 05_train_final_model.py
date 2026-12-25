import argparse
import json
import os

import numpy as np
import pandas as pd

TARGET = "Diabetes_binary"
NUM_FEATURES = ["BMI", "MentHlth", "PhysHlth"]

# 结构超参数（与 04 号脚本一致；d_ffn 在 04 中用的是默认值 128，这里显式写出，便于加载时复原）
MODEL_KWARGS = dict(d_token=48, n_blocks=2, n_heads=8, d_ffn=128, dropout=0.3)
TRAIN_KWARGS = dict(weight_decay=1e-4, lr=3e-4, n_epochs=100, batch_size=256,
                    warmup_epochs=10, patience=15, val_ratio=0.05)
QUICK_KWARGS = dict(n_epochs=20, warmup_epochs=3, patience=5)

# 用于调整平衡样本模型输出的目标先验，不代表个体的临床发病概率。
REAL_PREVALENCE = 0.139


def build_preprocessing(df: pd.DataFrame):
    """确定特征顺序、类别编码表，并返回编码后的特征矩阵。

    与 04 号脚本保持一致：数值特征 = BMI/MentHlth/PhysHlth，
    其余列（去掉目标、fold_id、预测列）都是类别特征，按排序后的取值编码为 0,1,2,...
    """
    drop = [TARGET, "fold_id"] + [c for c in df.columns if c.startswith("pred_")]
    cat_features = [c for c in df.columns if c not in NUM_FEATURES + drop]
    categories = {c: sorted(float(v) for v in df[c].unique()) for c in cat_features}

    X_cat = np.stack([df[c].map({v: i for i, v in enumerate(categories[c])}).values
                      for c in cat_features], axis=1).astype(np.int64)
    X_num_raw = df[NUM_FEATURES].values.astype(np.float64)
    mean = X_num_raw.mean(axis=0)
    scale = X_num_raw.std(axis=0)  # 与 StandardScaler 相同（总体标准差）
    scale[scale == 0] = 1.0
    X_num = (X_num_raw - mean) / scale
    y = df[TARGET].values.astype(np.float32)

    meta = {
        "num_features": NUM_FEATURES,
        "cat_features": cat_features,
        "categories": categories,
        "cat_cardinalities": [len(categories[c]) for c in cat_features],
        "scaler_mean": mean.tolist(),
        "scaler_scale": scale.tolist(),
        "train_positive_rate": float(y.mean()),
        "real_prevalence": REAL_PREVALENCE,
    }
    return X_num, X_cat, y, meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="快速训练（最多 20 轮）")
    args = parser.parse_args()

    import torch
    from sklearn.metrics import roc_auc_score
    from model import FTTransformerModel

    np.random.seed(42)
    torch.manual_seed(42)

    df = pd.read_csv("data/data.csv")
    X_num, X_cat, y, meta = build_preprocessing(df)
    print(f"样本数 {len(y)}，数值特征 {len(meta['num_features'])} 个，类别特征 {len(meta['cat_features'])} 个")

    train_kwargs = dict(TRAIN_KWARGS)
    if args.quick:
        train_kwargs.update(QUICK_KWARGS)
        print("快速模式：最多训练", train_kwargs["n_epochs"], "轮")

    ftt = FTTransformerModel(n_num_features=len(meta["num_features"]),
                             cat_cardinalities=meta["cat_cardinalities"],
                             **MODEL_KWARGS, **train_kwargs)
    ftt.fit(X_num, X_cat, y)

    # 这里是在训练数据上的 AUC，只用来确认模型训练正常；正式评估结果以 04 号脚本的五折交叉验证为准
    p = ftt.predict_proba(X_num, X_cat)
    print(f"训练集 AUC（仅作检查）：{roc_auc_score(y, p):.4f}，最佳轮次：{ftt.best_epoch}")

    os.makedirs("saved_model", exist_ok=True)
    torch.save(ftt.model.state_dict(), "saved_model/ftt.pt")
    meta.update(model_kwargs=MODEL_KWARGS, quick=args.quick, best_epoch=ftt.best_epoch)
    with open("saved_model/meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print("已保存：saved_model/ftt.pt, saved_model/meta.json")


if __name__ == "__main__":
    main()
