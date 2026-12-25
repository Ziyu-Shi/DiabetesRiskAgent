import numpy as np


class LogisticRegression:
    """梯度下降求解的逻辑回归二分类器。

    通过 Sigmoid 函数将特征的线性组合映射为患病概率,以二元交叉熵为损失,
    采用批量梯度下降迭代优化参数,并支持 L2 正则化以抑制过拟合。

    Parameters
    ----------
    learning_rate : float, optional
        学习率,默认 0.01。
    n_iters : int, optional
        梯度下降的迭代轮数,默认 1000。
    lambda_l2 : float, optional
        L2 正则化系数,0 表示不使用正则化,默认 0.0。
    verbose : bool, optional
        是否在训练过程中打印损失,默认 False。

    Attributes
    ----------
    weights : numpy.ndarray or None
        权重向量 w,形状 (n_features,),训练后赋值。
    bias : float or None
        偏置项 b,训练后赋值。
    loss_history : list of float
        每轮迭代的损失值,可用于绘制收敛曲线。
    """

    def __init__(self, learning_rate: float = 0.01, n_iters: int = 1000,
                 lambda_l2: float = 0.0, verbose: bool = False):
        self.learning_rate = learning_rate   # 学习率
        self.n_iters = n_iters               # 迭代轮数
        self.lambda_l2 = lambda_l2           # L2 正则化系数(0 表示不正则化)
        self.verbose = verbose               # 是否打印训练过程的损失
        self.weights = None                  # 权重向量 w
        self.bias = None                     # 偏置 b
        self.loss_history = []               # 每轮损失,便于画收敛曲线

    def _sigmoid(self, z: np.ndarray) -> np.ndarray:
        """Sigmoid 激活函数(含数值裁剪以防 exp 溢出)。

        Parameters
        ----------
        z : numpy.ndarray
            线性组合的输出。

        Returns
        -------
        numpy.ndarray
            映射到 (0, 1) 区间的概率值。
        """
        z = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z))

    def fit(self, X, y) -> "LogisticRegression":
        """训练模型(批量梯度下降)。

        Parameters
        ----------
        X : array-like
            特征矩阵,形状 (n_samples, n_features)。
        y : array-like
            二分类标签(0/1),形状 (n_samples,)。

        Returns
        -------
        LogisticRegression
            训练完成的自身实例(支持链式调用)。
        """
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        n_samples, n_features = X.shape

        # 参数初始化为 0
        self.weights = np.zeros(n_features)
        self.bias = 0.0

        # 梯度下降迭代
        for i in range(self.n_iters):
            # 1. 前向计算:线性组合 -> Sigmoid -> 预测概率
            linear = X @ self.weights + self.bias
            y_pred = self._sigmoid(linear)

            # 2. 计算梯度(二元交叉熵损失对 w、b 的偏导)
            error = y_pred - y                       # 预测与真实之差
            dw = (X.T @ error) / n_samples           # 对 w 的梯度
            db = np.sum(error) / n_samples           # 对 b 的梯度
            dw += (self.lambda_l2 / n_samples) * self.weights  # L2 正则项(不作用于 bias)

            # 3. 更新参数
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

            # 4. 记录损失(二元交叉熵 + L2 正则项)
            eps = 1e-15  # 防止 log(0)
            loss = -np.mean(
                y * np.log(y_pred + eps) + (1 - y) * np.log(1 - y_pred + eps)
            )
            loss += (self.lambda_l2 / (2 * n_samples)) * np.sum(self.weights ** 2)
            self.loss_history.append(loss)

            if self.verbose and (i + 1) % 100 == 0:
                print(f"Iter {i + 1}/{self.n_iters}, Loss: {loss:.4f}")

        return self

    def predict_proba(self, X) -> np.ndarray:
        """预测患病概率(置信度)。

        Parameters
        ----------
        X : array-like
            特征矩阵,形状 (n_samples, n_features)。

        Returns
        -------
        numpy.ndarray
            患病概率,形状 (n_samples,),取值 [0, 1]。
        """
        X = np.asarray(X, dtype=float)
        return self._sigmoid(X @ self.weights + self.bias)

    def predict(self, X, threshold: float = 0.5) -> np.ndarray:
        """预测二分类标签。

        Parameters
        ----------
        X : array-like
            特征矩阵,形状 (n_samples, n_features)。
        threshold : float, optional
            判为正类的概率阈值,默认 0.5。

        Returns
        -------
        numpy.ndarray
            预测标签(0/1),形状 (n_samples,)。
        """
        return (self.predict_proba(X) >= threshold).astype(int)