import json
from pathlib import Path

import numpy as np
import torch

from model import FTTransformerModel

MODEL_DIR = Path("saved_model")

FEATURE_CN = {
    "HighBP": "高血压", "HighChol": "高胆固醇", "CholCheck": "近 5 年查过胆固醇", "BMI": "BMI",
    "Smoker": "吸烟史", "Stroke": "中风史", "HeartDiseaseorAttack": "冠心病/心梗史",
    "PhysActivity": "近 30 天有运动", "Fruits": "每天吃水果", "Veggies": "每天吃蔬菜",
    "HvyAlcoholConsump": "大量饮酒", "AnyHealthcare": "有医疗保险", "NoDocbcCost": "因费用未就医",
    "GenHlth": "自评健康", "MentHlth": "心理状态不佳天数", "PhysHlth": "身体不适天数",
    "DiffWalk": "行走困难", "Sex": "性别", "Age": "年龄段", "Education": "教育程度", "Income": "收入",
}

AGE_LABELS = ["18-24 岁", "25-29 岁", "30-34 岁", "35-39 岁", "40-44 岁", "45-49 岁", "50-54 岁",
              "55-59 岁", "60-64 岁", "65-69 岁", "70-74 岁", "75-79 岁", "80 岁及以上"]
GENHLTH_LABELS = ["极好", "很好", "好", "一般", "差"]
EDU_LABELS = ["未上过学", "小学至初中", "高中未毕业", "高中毕业", "大学未毕业/专科", "本科及以上"]
INCOME_LABELS = ["< 7 万元", "7-10.5 万元", "10.5-14 万元", "14-17.5 万元",
                 "17.5-24.5 万元", "24.5-35 万元", "35-52.5 万元", "≥ 52.5 万元"]
_LABEL_TABLES = {"Age": AGE_LABELS, "GenHlth": GENHLTH_LABELS, "Education": EDU_LABELS, "Income": INCOME_LABELS}


def readable_value(feature, v):
    """把数据集里的编码转成人能看懂的文字，例如 Age=8 → '55-59 岁'，HighBP=1 → '是'。"""
    if feature in _LABEL_TABLES:
        return _LABEL_TABLES[feature][int(v) - 1]
    if feature == "Sex":
        return "男" if int(v) == 1 else "女"
    if feature in ("BMI",):
        return str(v)
    if feature in ("MentHlth", "PhysHlth"):
        return f"{int(v)} 天"
    return "是" if int(v) == 1 else "否"


# 可以通过生活方式或治疗改变的因素：(特征, 描述, 改善后的取值函数)
# 吸烟史（一生是否吸过 100 支）无法通过戒烟改变，所以不放进来
WHAT_IF = [
    ("BMI", "BMI 降到 24", lambda v: min(v, 24)),
    ("HighBP", "血压控制到正常", lambda v: 0),
    ("HighChol", "胆固醇控制到正常", lambda v: 0),
    ("PhysActivity", "开始规律运动", lambda v: 1),
    ("Fruits", "每天吃水果", lambda v: 1),
    ("Veggies", "每天吃蔬菜", lambda v: 1),
    ("HvyAlcoholConsump", "不再大量饮酒", lambda v: 0),
]

# 风险分档阈值（基于校正后的概率）。演示用的经验值，正式实验可按验证集分布确定
LEVELS = [(0.10, "低风险"), (0.30, "中等风险"), (1.01, "较高风险")]


class RiskModel:
    def __init__(self, model_dir):
        model_dir = Path(model_dir)
        if not (model_dir / "meta.json").exists() or not (model_dir / "ftt.pt").exists():
            raise FileNotFoundError(
                f"没有找到训练好的模型：{model_dir}\n"
                "请先在项目根目录运行 python 05_train_final_model.py")
        self.meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
        self.num_features = self.meta["num_features"]
        self.cat_features = self.meta["cat_features"]
        self.features = self.num_features + self.cat_features  # 与注意力权重的顺序一致
        self.mean = np.array(self.meta["scaler_mean"])
        self.scale = np.array(self.meta["scaler_scale"])
        self.ftt = self._load_ftt(model_dir)

    def _load_ftt(self, model_dir):
        m = FTTransformerModel(n_num_features=len(self.num_features),
                               cat_cardinalities=self.meta["cat_cardinalities"],
                               device="cpu", **self.meta["model_kwargs"])
        state = torch.load(model_dir / "ftt.pt", map_location=m.device)
        m.model.load_state_dict(state)
        m.model.eval()
        return m

    # ---------- 预处理：与训练时完全一致 ----------
    def _encode_cat(self, feature, value):
        cats = self.meta["categories"][feature]
        # 取最接近的类别，防止输入了训练时没出现过的取值
        return int(np.argmin([abs(c - float(value)) for c in cats]))

    def preprocess(self, profiles):
        X_num = np.array([[float(p[f]) for f in self.num_features] for p in profiles])
        X_num = (X_num - self.mean) / self.scale
        X_cat = np.array([[self._encode_cat(f, p[f]) for f in self.cat_features] for p in profiles],
                         dtype=np.int64)
        return X_num, X_cat

    # ---------- 概率校正 ----------
    def calibrate(self, p):
        """根据训练样本正类比例和预设目标先验调整模型输出的几率。"""
        pi_train = self.meta["train_positive_rate"]
        pi_real = self.meta["real_prevalence"]
        ratio = (pi_real / (1 - pi_real)) / (pi_train / (1 - pi_train))
        p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
        odds = p / (1 - p) * ratio
        return odds / (1 + odds)

    @staticmethod
    def level(p_cal):
        return next(name for thr, name in LEVELS if p_cal < thr)

    def _predict(self, profiles):
        X_num, X_cat = self.preprocess(profiles)
        return np.asarray(self.ftt.predict_proba(X_num, X_cat), dtype=float).reshape(-1)

    # ---------- 对外接口 ----------
    def assess(self, profile):
        raw = float(self._predict([profile])[0])
        cal = float(self.calibrate(raw))
        return {
            "calibrated_probability": round(cal, 3),
            "level": self.level(cal),
            "raw_probability": round(raw, 3),
            "note": "calibrated_probability 使用元数据中的目标先验作概率调整，不等于临床校准；"
                    "raw_probability 为模型原始输出。两者均非未来发病概率或诊断结论",
        }

    def explain(self, profile, top_k):
        X_num, X_cat = self.preprocess([profile])
        w = np.asarray(self.ftt.get_attention(X_num, X_cat), dtype=float).reshape(-1)
        w = w / w.sum() if w.sum() > 0 else w
        order = np.argsort(-w)[:top_k]
        attention_top = [{"feature": self.features[i], "name": FEATURE_CN.get(self.features[i], self.features[i]),
                          "value": readable_value(self.features[i], profile[self.features[i]]),
                          "attention": round(float(w[i]), 3)}
                         for i in order]

        # "如果改变会怎样"：把每个可改变的因素改到健康水平，看模型预测的风险变化
        base = float(self.calibrate(self._predict([profile])[0]))
        cands = []
        for feat, desc, fn in WHAT_IF:
            new_v = fn(profile[feat])
            if new_v != profile[feat]:
                cands.append((feat, desc, new_v, {**profile, feat: new_v}))
        what_if = []
        if cands:
            after = self.calibrate(self._predict([c[3] for c in cands]))
            for (feat, desc, new_v, _), p_after in zip(cands, after):
                what_if.append({"change": desc, "feature": feat, "from": profile[feat], "to": new_v,
                                "risk_before": round(base, 3), "risk_after": round(float(p_after), 3),
                                "delta": round(float(p_after) - base, 3)})
            what_if.sort(key=lambda d: d["delta"])
        return {
            "attention_top": attention_top,
            "what_if": what_if,
            "note": "attention 表示模型重点关注的指标，不等于因果；what_if 是模型模拟的风险变化，仅供参考",
        }
