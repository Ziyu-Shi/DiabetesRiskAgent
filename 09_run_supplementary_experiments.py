"""
补充实验：每次运行一个（方案, 折, 种子）组合，结果写入 data/supplement/，不改动 pred_data.csv。

方案：
    ftt_periodic    04 号脚本的最终配置，数值特征用周期性激活编码
    ftt_linear      其余完全相同，仅把数值特征换成原始 FT-Transformer 的线性令牌化
    tabnet_inner    03 号脚本的 TabNet 配置，早停改用训练折内部划出的 5% 验证集

在项目根目录运行
    python 09_run_supplementary_experiments.py --variant ftt_linear --fold 0 --seed 42
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pytorch_tabnet.tab_model import TabNetClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from model import FTTransformerModel

TARGET = "Diabetes_binary"
NUM_FEATURES = ["BMI", "MentHlth", "PhysHlth"]
VAL_RATIO = 0.05


class LinearTokenizer(torch.nn.Module):
    """数值特征 t_i = x_i * W_i + b_i，类别嵌入沿用原令牌化层的同一组初始权重。"""

    def __init__(self, base, d_token, seed):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        bound = d_token ** -0.5
        shape = (base.n_num_features, d_token)
        self.weight = torch.nn.Parameter(torch.empty(shape).uniform_(-bound, bound, generator=generator))
        self.bias = torch.nn.Parameter(torch.empty(shape).uniform_(-bound, bound, generator=generator))
        self.cat_embeddings = base.cat_embeddings

    def forward(self, x_num, x_cat):
        num_tokens = x_num.unsqueeze(-1) * self.weight + self.bias
        cat_tokens = torch.stack([emb(x_cat[:, i]) for i, emb in enumerate(self.cat_embeddings)], dim=1)
        return torch.cat([num_tokens, cat_tokens], dim=1)


parser = argparse.ArgumentParser()
parser.add_argument("--variant", choices=["ftt_periodic", "ftt_linear", "tabnet_inner"], required=True)
parser.add_argument("--fold", type=int, choices=range(5), required=True)
parser.add_argument("--seed", type=int, required=True)
args = parser.parse_args()

# ============================================================
# 数据：与 03、04 号脚本相同的编码、划分和仅在训练折拟合的标准化
# ============================================================
df = pd.read_csv("data/data.csv")
cat_features = [c for c in df.columns if c not in NUM_FEATURES + [TARGET, "fold_id"]]
for c in cat_features:
    df[c] = df[c].astype("category").cat.codes
cat_cardinalities = [int(df[c].max()) + 1 for c in cat_features]

train_df, test_df = df[df["fold_id"] != args.fold], df[df["fold_id"] == args.fold]
scaler = StandardScaler().fit(train_df[NUM_FEATURES])
Xtr_num, Xte_num = scaler.transform(train_df[NUM_FEATURES]), scaler.transform(test_df[NUM_FEATURES])
Xtr_cat, Xte_cat = train_df[cat_features].values, test_df[cat_features].values
y_train, y_test = train_df[TARGET].values, test_df[TARGET].values

# ============================================================
# 训练
# ============================================================
np.random.seed(args.seed)
torch.manual_seed(args.seed)

if args.variant == "tabnet_inner":
    # 与 FTTransformerModel.fit 相同的内部验证集划分
    perm = np.random.RandomState(42).permutation(len(y_train))
    n_val = int(len(y_train) * VAL_RATIO)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    Xtr, Xte = np.hstack([Xtr_num, Xtr_cat]), np.hstack([Xte_num, Xte_cat])
    model = TabNetClassifier(seed=args.seed, verbose=0)
    model.fit(Xtr[tr_idx], y_train[tr_idx], eval_set=[(Xtr[val_idx], y_train[val_idx])], eval_metric=["auc"], max_epochs=50, patience=10, batch_size=1024)
    p_train, p_test = model.predict_proba(Xtr)[:, 1], model.predict_proba(Xte)[:, 1]
else:
    model = FTTransformerModel(n_num_features=len(NUM_FEATURES), cat_cardinalities=cat_cardinalities, d_token=48, n_blocks=2, n_heads=8, d_ffn=128, dropout=0.3, lr=3e-4, weight_decay=1e-4, n_epochs=100, batch_size=256, warmup_epochs=10, patience=15, val_ratio=VAL_RATIO, device=None)
    if args.variant == "ftt_linear":
        model.model.tokenizer = LinearTokenizer(base=model.model.tokenizer, d_token=48, seed=args.seed).to(model.device)
    # 重新设种，使两种编码的批次顺序和 Dropout 随机流一致
    torch.manual_seed(args.seed)
    model.fit(Xtr_num, Xtr_cat, y_train)
    p_train, p_test = model.predict_proba(Xtr_num, Xtr_cat), model.predict_proba(Xte_num, Xte_cat)

# ============================================================
# 保存
# ============================================================
out_dir = Path("data/supplement")
out_dir.mkdir(parents=True, exist_ok=True)
stem = f"{args.variant}_fold{args.fold}_seed{args.seed}"
pd.DataFrame({"row": test_df.index, "y": y_test, "p": p_test}).to_csv(out_dir / f"{stem}.csv", index=False)
result = {
    "variant": args.variant, "fold": args.fold, "seed": args.seed, "best_epoch": int(model.best_epoch),
    "train_auc": roc_auc_score(y_train, p_train), "test_auc": roc_auc_score(y_test, p_test)
}
(out_dir / f"{stem}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
print(result)
