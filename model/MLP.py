import torch
import torch.nn as nn
import numpy as np
from typing import Optional


# ============================================================
# 1. MLP 网络结构(多层感知机)
# ============================================================
class MLP(nn.Module):
    """多层感知机网络。

    将所有特征拼成一个向量,依次经过若干 [线性层 -> 批归一化 -> ReLU -> Dropout]
    堆叠的隐藏层,最终由输出层映射为分类 logit。

    Parameters
    ----------
    n_features : int
        输入特征的维度。
    hidden_dims : tuple of int, optional
        各隐藏层的神经元个数,默认 (128, 64)。
    dropout : float, optional
        Dropout 比率,默认 0.2。
    n_classes : int, optional
        输出维度,二分类为 1,默认 1。
    """

    def __init__(self, n_features: int, hidden_dims: tuple = (128, 64),
                 dropout: float = 0.2, n_classes: int = 1):
        super().__init__()

        layers = []
        in_dim = n_features
        # 按 hidden_dims 依次堆叠 [线性层 -> 批归一化 -> ReLU -> Dropout]
        for h in hidden_dims:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.BatchNorm1d(h))   # 批归一化,稳定训练、加速收敛
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            in_dim = h
        # 输出层:映射到 n_classes 个 logit(二分类为 1)
        layers.append(nn.Linear(in_dim, n_classes))

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播。

        Parameters
        ----------
        x : torch.Tensor
            输入特征,形状 (batch, n_features)。

        Returns
        -------
        torch.Tensor
            分类 logit,形状 (batch,)。
        """
        return self.network(x).squeeze(-1)


# ============================================================
# 2. 训练/预测封装类(统一接口)
# ============================================================
class MLPModel:
    """MLP 的训练与预测封装,提供 fit/predict 等统一接口。

    采用 AdamW 优化器与二元交叉熵损失,以小批量梯度下降进行训练。

    Parameters
    ----------
    n_features : int
        输入特征维度。
    hidden_dims : tuple of int, optional
        各隐藏层神经元个数,默认 (128, 64)。
    dropout : float, optional
        Dropout 比率,默认 0.2。
    lr : float, optional
        学习率,默认 1e-3。
    weight_decay : float, optional
        权重衰减(L2 正则化)系数,默认 1e-5。
    n_epochs : int, optional
        训练轮数,默认 50。
    batch_size : int, optional
        批大小,默认 256。
    device : str or None, optional
        运行设备,None 时自动选择 cuda/cpu。

    Attributes
    ----------
    model : MLP
        被封装的 MLP 网络实例。
    loss_history : list of float
        每轮的平均训练损失,可用于绘制收敛曲线。
    """

    def __init__(self, n_features: int, hidden_dims: tuple = (128, 64),
                 dropout: float = 0.2, lr: float = 1e-3,
                 weight_decay: float = 1e-5, n_epochs: int = 50,
                 batch_size: int = 256, device: Optional[str] = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = MLP(n_features, hidden_dims, dropout).to(self.device)
        self.lr = lr
        self.weight_decay = weight_decay     # 权重衰减(L2 正则化),惩罚过大的权重
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.loss_history = []               # 每轮损失,可画收敛曲线

    def fit(self, X, y) -> "MLPModel":
        """训练模型(小批量梯度下降)。

        Parameters
        ----------
        X : array-like
            标准化后的全部特征矩阵,形状 (n_samples, n_features)。
        y : array-like
            二分类标签(0/1),形状 (n_samples,)。

        Returns
        -------
        MLPModel
            训练完成的自身实例。
        """
        self.model.train()
        X = torch.tensor(np.asarray(X), dtype=torch.float32, device=self.device)
        y = torch.tensor(np.asarray(y).ravel(), dtype=torch.float32, device=self.device)

        optimizer = torch.optim.AdamW(self.model.parameters(),
                                      lr=self.lr, weight_decay=self.weight_decay)
        criterion = nn.BCEWithLogitsLoss()   # 内含 Sigmoid,数值更稳定
        n = X.shape[0]

        for epoch in range(self.n_epochs):
            perm = torch.randperm(n)         # 每轮打乱样本顺序
            epoch_loss = 0.0
            for i in range(0, n, self.batch_size):
                idx = perm[i:i + self.batch_size]
                optimizer.zero_grad()
                logits = self.model(X[idx])
                loss = criterion(logits, y[idx])
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * len(idx)
            self.loss_history.append(epoch_loss / n)
        return self

    @torch.no_grad()
    def predict_proba(self, X) -> np.ndarray:
        """预测患病概率(置信度)。

        Parameters
        ----------
        X : array-like
            标准化后的特征矩阵,形状 (n_samples, n_features)。

        Returns
        -------
        numpy.ndarray
            患病概率,形状 (n_samples,),取值 [0, 1]。
        """
        self.model.eval()
        X = torch.tensor(np.asarray(X), dtype=torch.float32, device=self.device)
        logits = self.model(X)
        return torch.sigmoid(logits).cpu().numpy()

    def predict(self, X, threshold: float = 0.5) -> np.ndarray:
        """预测二分类标签。

        Parameters
        ----------
        X : array-like
            标准化后的特征矩阵,形状 (n_samples, n_features)。
        threshold : float, optional
            判为正类的概率阈值,默认 0.5。

        Returns
        -------
        numpy.ndarray
            预测标签(0/1),形状 (n_samples,)。
        """
        return (self.predict_proba(X) >= threshold).astype(int)