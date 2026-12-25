import math
import copy
from typing import Optional

import torch
import numpy as np
import torch.nn as nn
from sklearn.metrics import roc_auc_score


# ============================================================
# 1. 特征令牌化:将数值特征与类别特征转化为 token
# ============================================================
class FeatureTokenizer(nn.Module):
    """将数值特征与类别特征令牌化为统一维度的标记向量。

    数值特征采用周期性激活编码:x -> [sin(f·x), cos(f·x)] -> Linear -> d_token,
    其中 f 为可学习频率,相比线性令牌化能表达数值特征的非线性/周期性模式。
    类别特征则通过各自的嵌入表映射为 d_token 维向量。

    Parameters
    ----------
    n_num_features : int
        数值型特征的个数。
    cat_cardinalities : list of int
        每个类别型特征的类别数量列表。
    d_token : int
        标记(token)的嵌入维度。
    n_frequencies : int, optional
        每个数值特征使用的可学习频率个数,默认 8。

    Attributes
    ----------
    frequencies : nn.Parameter
        数值特征的可学习频率系数,形状 (n_num_features, n_frequencies)。
    num_linear : nn.ModuleList
        每个数值特征独立的线性映射层。
    cat_embeddings : nn.ModuleList
        每个类别特征对应的嵌入表。
    """

    def __init__(self, n_num_features: int, cat_cardinalities: list,
                 d_token: int, n_frequencies: int = 8):
        super().__init__()
        self.n_num_features = n_num_features          # 数值特征个数
        self.cat_cardinalities = cat_cardinalities    # 每个类别特征的类别数列表
        self.n_frequencies = n_frequencies            # 每个数值特征的频率个数

        # ---- 数值特征:周期性激活编码的可学习参数 ----
        if n_num_features > 0:
            # 每个数值特征有 n_frequencies 个可学习频率系数,形状 (n_num_features, n_frequencies)
            self.frequencies = nn.Parameter(
                torch.randn(n_num_features, n_frequencies) * 0.1
            )
            # 把 [sin; cos] 拼接后的 2*n_frequencies 维线性映射到 d_token,每个数值特征独立一层
            self.num_linear = nn.ModuleList([
                nn.Linear(2 * n_frequencies, d_token)
                for _ in range(n_num_features)
            ])

        # ---- 类别特征的 embedding 表 ----
        if len(cat_cardinalities) > 0:
            self.cat_embeddings = nn.ModuleList([
                nn.Embedding(cardinality, d_token)
                for cardinality in cat_cardinalities
            ])

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        """前向传播:输出令牌化后的标记序列。

        Parameters
        ----------
        x_num : torch.Tensor
            数值特征张量,形状 (batch, n_num_features)。
        x_cat : torch.Tensor
            类别特征张量(整数编码),形状 (batch, n_cat_features)。

        Returns
        -------
        torch.Tensor
            令牌化后的标记序列,形状 (batch, n_num + n_cat, d_token)。
        """
        tokens = []

        # ---- 数值特征令牌化:周期性激活编码 ----
        if self.n_num_features > 0:
            num_tokens = []
            for i in range(self.n_num_features):
                xi = x_num[:, i].unsqueeze(-1)                       # (batch, 1)
                # 乘频率系数并乘 2pi,frequencies[i] 广播到 (batch, n_frequencies)
                scaled = 2 * math.pi * xi * self.frequencies[i].unsqueeze(0)
                # 周期性激活:拼接 sin 与 cos -> (batch, 2*n_frequencies)
                periodic = torch.cat([torch.sin(scaled), torch.cos(scaled)], dim=-1)
                # 线性映射到 d_token -> (batch, 1, d_token)
                token_i = self.num_linear[i](periodic).unsqueeze(1)
                num_tokens.append(token_i)
            num_tokens = torch.cat(num_tokens, dim=1)                # (batch, n_num, d_token)
            tokens.append(num_tokens)

        # ---- 类别特征令牌化:查嵌入表 ----
        if len(self.cat_cardinalities) > 0:
            cat_tokens = []
            for i, emb in enumerate(self.cat_embeddings):
                cat_tokens.append(emb(x_cat[:, i]).unsqueeze(1))
            cat_tokens = torch.cat(cat_tokens, dim=1)                # (batch, n_cat, d_token)
            tokens.append(cat_tokens)

        # 拼接所有 token:(batch, n_num + n_cat, d_token)
        return torch.cat(tokens, dim=1)


# ============================================================
# 2. 单层 Transformer 编码器(多头自注意力 + 前馈网络)
# ============================================================
class TransformerBlock(nn.Module):
    """单层 Transformer 编码器,采用 Pre-LN 结构。

    包含多头自注意力与前馈网络两个子层,每个子层前置层归一化并使用残差连接。

    Parameters
    ----------
    d_token : int
        标记的嵌入维度。
    n_heads : int
        多头自注意力的头数。
    d_ffn : int
        前馈网络隐藏层的维度。
    dropout : float
        Dropout 比率。
    """

    def __init__(self, d_token: int, n_heads: int, d_ffn: int, dropout: float):
        super().__init__()
        # 多头自注意力(batch_first=True 表示输入形状为 (batch, seq, dim))
        self.attention = nn.MultiheadAttention(
            embed_dim=d_token, num_heads=n_heads,
            dropout=dropout, batch_first=True
        )
        # 前馈网络(两层线性 + GELU 激活)
        self.ffn = nn.Sequential(
            nn.Linear(d_token, d_ffn),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ffn, d_token),
        )
        self.norm1 = nn.LayerNorm(d_token)
        self.norm2 = nn.LayerNorm(d_token)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        """前向传播。

        Parameters
        ----------
        x : torch.Tensor
            输入标记序列,形状 (batch, seq_len, d_token)。
        return_attention : bool, optional
            是否返回注意力权重,默认 False。

        Returns
        -------
        x : torch.Tensor
            输出标记序列,形状 (batch, seq_len, d_token)。
        attn_weights : torch.Tensor or None
            若 return_attention 为 True,返回平均后的注意力权重
            (形状 (batch, seq_len, seq_len)),否则返回 None。
        """
        # 自注意力子层 + 残差(Pre-LN)
        x_norm = self.norm1(x)
        attn_out, attn_weights = self.attention(
            x_norm, x_norm, x_norm,
            need_weights=return_attention,
            average_attn_weights=True   # 将多头注意力平均为单个权重矩阵
        )
        x = x + self.dropout(attn_out)
        # 前馈子层 + 残差
        x_norm = self.norm2(x)
        x = x + self.ffn(x_norm)

        if return_attention:
            return x, attn_weights
        return x, None


# ============================================================
# 3. 完整的 FT-Transformer 模型
# ============================================================
class FTTransformer(nn.Module):
    """完整的 FT-Transformer 模型。

    流程为:特征令牌化 -> 拼接可学习的 [CLS] 标记 -> 多层 Transformer 编码器
    -> 取 [CLS] 输出经分类头得到 logit。

    Parameters
    ----------
    n_num_features : int
        数值型特征个数。
    cat_cardinalities : list of int
        每个类别型特征的类别数量列表。
    d_token : int, optional
        标记嵌入维度,默认 64。
    n_blocks : int, optional
        Transformer 编码器层数,默认 3。
    n_heads : int, optional
        多头自注意力头数,默认 8。
    d_ffn : int, optional
        前馈网络隐藏层维度,默认 128。
    dropout : float, optional
        Dropout 比率,默认 0.1。
    n_classes : int, optional
        输出维度,二分类为 1,默认 1。
    n_frequencies : int, optional
        数值特征周期编码的频率个数,默认 8。
    """

    def __init__(self, n_num_features: int, cat_cardinalities: list,
                 d_token: int = 64, n_blocks: int = 3, n_heads: int = 8,
                 d_ffn: int = 128, dropout: float = 0.1,
                 n_classes: int = 1, n_frequencies: int = 8):
        super().__init__()
        self.tokenizer = FeatureTokenizer(n_num_features, cat_cardinalities,
                                          d_token, n_frequencies)
        # 可学习的 [CLS] 标记,用于聚合全局信息做分类
        self.cls_token = nn.Parameter(torch.empty(1, 1, d_token))
        nn.init.normal_(self.cls_token, std=0.01)
        self.blocks = nn.ModuleList([
            TransformerBlock(d_token, n_heads, d_ffn, dropout)
            for _ in range(n_blocks)
        ])
        self.norm = nn.LayerNorm(d_token)
        self.head = nn.Linear(d_token, n_classes)

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor,
                return_attention: bool = False):
        """前向传播。

        Parameters
        ----------
        x_num : torch.Tensor
            数值特征,形状 (batch, n_num_features)。
        x_cat : torch.Tensor
            类别特征(整数编码),形状 (batch, n_cat_features)。
        return_attention : bool, optional
            是否返回各层注意力权重,默认 False。

        Returns
        -------
        logits : torch.Tensor
            分类 logit,形状 (batch,)。
        attentions : list of torch.Tensor, optional
            若 return_attention 为 True,额外返回每层的注意力权重列表。
        """
        x = self.tokenizer(x_num, x_cat)
        # 在序列最前端拼接 [CLS] 标记
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], dim=1)

        attentions = []   # 收集每层注意力权重
        for block in self.blocks:
            x, attn = block(x, return_attention=return_attention)
            if return_attention:
                attentions.append(attn)

        # 取 [CLS] 标记输出 -> 层归一化 -> 分类头
        cls_output = self.norm(x[:, 0])
        logits = self.head(cls_output).squeeze(-1)

        if return_attention:
            return logits, attentions
        return logits


# ============================================================
# 4. 训练/预测封装类(统一接口 + 学习率调度 + 早停)
# ============================================================
class FTTransformerModel:
    """FT-Transformer 的训练与预测封装,提供 fit/predict 等统一接口。

    内部实现了 AdamW 优化、warmup + 余弦退火学习率调度,以及基于内部验证集
    的早停机制(从训练数据中划出一部分用于监控,绝不使用测试数据)。

    Parameters
    ----------
    n_num_features : int
        数值型特征个数。
    cat_cardinalities : list of int
        每个类别型特征的类别数量列表。
    d_token, n_blocks, n_heads, d_ffn, dropout, n_frequencies
        FT-Transformer 的结构超参数,含义见 FTTransformer。
    lr : float, optional
        初始学习率,默认 1e-3。
    weight_decay : float, optional
        权重衰减系数,默认 1e-5。
    n_epochs : int, optional
        最大训练轮数,默认 50。
    batch_size : int, optional
        批大小,默认 256。
    warmup_epochs : int, optional
        学习率预热轮数,默认 5。
    patience : int, optional
        早停容忍轮数(验证 AUC 连续多少轮不提升则停止),默认 10。
    val_ratio : float, optional
        从训练集中划出作为内部验证集的比例,默认 0.1。
    device : str or None, optional
        运行设备,None 时自动选择 cuda/cpu。

    Attributes
    ----------
    model : FTTransformer
        被封装的 FT-Transformer 实例。
    loss_history : list of float
        每轮的平均训练损失。
    val_auc_history : list of float
        每轮的验证集 AUC。
    best_epoch : int or None
        早停时验证表现最佳的轮次。
    """

    def __init__(self, n_num_features: int, cat_cardinalities: list,
                 d_token: int = 64, n_blocks: int = 3, n_heads: int = 8,
                 d_ffn: int = 128, dropout: float = 0.1,
                 lr: float = 1e-3, weight_decay: float = 1e-5,
                 n_epochs: int = 50, batch_size: int = 256,
                 warmup_epochs: int = 5, patience: int = 10,
                 val_ratio: float = 0.1, device: Optional[str] = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = FTTransformer(
            n_num_features, cat_cardinalities,
            d_token, n_blocks, n_heads, d_ffn, dropout
        ).to(self.device)
        self.lr = lr
        self.weight_decay = weight_decay
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.warmup_epochs = warmup_epochs
        self.patience = patience
        self.val_ratio = val_ratio
        self.loss_history = []
        self.val_auc_history = []
        self.best_epoch = None

    def _lr_lambda(self, current_epoch: int) -> float:
        """计算学习率倍率(warmup + 余弦退火)。

        Parameters
        ----------
        current_epoch : int
            当前训练轮次(从 0 开始)。

        Returns
        -------
        float
            相对初始学习率的倍率系数。
        """
        if current_epoch < self.warmup_epochs:
            # warmup:从 0 线性升到 1
            return (current_epoch + 1) / self.warmup_epochs
        # 余弦退火:从 1 平滑降到 0
        progress = (current_epoch - self.warmup_epochs) / max(1, self.n_epochs - self.warmup_epochs)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    def fit(self, X_num, X_cat, y) -> "FTTransformerModel":
        """训练模型(含内部验证集早停)。

        Parameters
        ----------
        X_num : array-like
            标准化后的数值特征,形状 (n_samples, n_num_features)。
        X_cat : array-like
            整数编码的类别特征,形状 (n_samples, n_cat_features)。
        y : array-like
            二分类标签(0/1),形状 (n_samples,)。

        Returns
        -------
        FTTransformerModel
            训练完成的自身实例(权重已回滚至验证最优)。
        """
        X_num = np.asarray(X_num)
        X_cat = np.asarray(X_cat)
        y = np.asarray(y).ravel()
        n_total = X_num.shape[0]

        # 从训练数据中切出内部验证集用于早停(固定种子,绝不使用测试折)
        rng = np.random.RandomState(42)
        perm = rng.permutation(n_total)
        n_val = int(n_total * self.val_ratio)
        val_idx, tr_idx = perm[:n_val], perm[n_val:]

        Xn = torch.tensor(X_num, dtype=torch.float32, device=self.device)
        Xc = torch.tensor(X_cat, dtype=torch.long, device=self.device)
        yt = torch.tensor(y, dtype=torch.float32, device=self.device)

        Xn_tr, Xc_tr, y_tr = Xn[tr_idx], Xc[tr_idx], yt[tr_idx]
        Xn_val, Xc_val = Xn[val_idx], Xc[val_idx]
        y_val_np = y[val_idx]

        optimizer = torch.optim.AdamW(self.model.parameters(),
                                      lr=self.lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, self._lr_lambda)
        criterion = nn.BCEWithLogitsLoss()
        n_tr = Xn_tr.shape[0]

        best_val_auc = -1.0
        best_state = None
        epochs_no_improve = 0

        for epoch in range(self.n_epochs):
            # ---- 训练一个 epoch ----
            self.model.train()
            batch_perm = torch.randperm(n_tr)
            epoch_loss = 0.0
            for i in range(0, n_tr, self.batch_size):
                idx = batch_perm[i:i + self.batch_size]
                optimizer.zero_grad()
                logits = self.model(Xn_tr[idx], Xc_tr[idx])
                loss = criterion(logits, y_tr[idx])
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * len(idx)
            self.loss_history.append(epoch_loss / n_tr)
            scheduler.step()   # 每个 epoch 更新学习率

            # ---- 内部验证集评估,用于早停 ----
            self.model.eval()
            with torch.no_grad():
                val_logits = self.model(Xn_val, Xc_val)
                val_proba = torch.sigmoid(val_logits).cpu().numpy()
            val_auc = roc_auc_score(y_val_np, val_proba)
            self.val_auc_history.append(val_auc)

            # ---- 早停判断 ----
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                best_state = copy.deepcopy(self.model.state_dict())  # 保存最佳权重
                self.best_epoch = epoch
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= self.patience:
                    print(f"早停触发于 epoch {epoch}(最佳 epoch {self.best_epoch}, "
                          f"验证AUC {best_val_auc:.4f})")
                    break

        # 回滚到验证表现最佳的权重
        if best_state is not None:
            self.model.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def predict_proba(self, X_num, X_cat) -> np.ndarray:
        """预测患病概率(置信度)。

        Parameters
        ----------
        X_num : array-like
            标准化后的数值特征。
        X_cat : array-like
            整数编码的类别特征。

        Returns
        -------
        numpy.ndarray
            患病概率,形状 (n_samples,),取值 [0, 1]。
        """
        self.model.eval()
        X_num = torch.tensor(np.asarray(X_num), dtype=torch.float32, device=self.device)
        X_cat = torch.tensor(np.asarray(X_cat), dtype=torch.long, device=self.device)
        logits = self.model(X_num, X_cat)
        return torch.sigmoid(logits).cpu().numpy()

    def predict(self, X_num, X_cat, threshold: float = 0.5) -> np.ndarray:
        """预测二分类标签。

        Parameters
        ----------
        X_num : array-like
            标准化后的数值特征。
        X_cat : array-like
            整数编码的类别特征。
        threshold : float, optional
            判为正类(患病)的概率阈值,默认 0.5。

        Returns
        -------
        numpy.ndarray
            预测标签(0/1),形状 (n_samples,)。
        """
        return (self.predict_proba(X_num, X_cat) >= threshold).astype(int)

    @torch.no_grad()
    def get_attention(self, X_num, X_cat) -> np.ndarray:
        """提取 [CLS] 标记对各特征的平均注意力权重。

        反映模型在分类时对各特征的关注程度(注意:注意力权重不等同于
        特征的预测重要性)。

        Parameters
        ----------
        X_num : array-like
            标准化后的数值特征。
        X_cat : array-like
            整数编码的类别特征。

        Returns
        -------
        numpy.ndarray
            各特征的平均注意力权重,形状 (n_features,),
            顺序为 [数值特征..., 类别特征...]。
        """
        self.model.eval()
        X_num = torch.tensor(np.asarray(X_num), dtype=torch.float32, device=self.device)
        X_cat = torch.tensor(np.asarray(X_cat), dtype=torch.long, device=self.device)

        _, attentions = self.model(X_num, X_cat, return_attention=True)
        # 取最后一层注意力,[CLS](第0个query)对各特征(去掉对自身)的权重
        attn = attentions[-1]              # (batch, seq, seq)
        cls_attn = attn[:, 0, 1:]          # (batch, n_features)
        return cls_attn.mean(dim=0).cpu().numpy()   # 对 batch 平均 -> (n_features,)