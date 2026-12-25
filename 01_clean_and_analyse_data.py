import pandas as pd
from scipy.stats import chi2_contingency

# 读取数据与特征分组
df = pd.read_csv("data/raw_data.csv")
TARGET = "Diabetes_binary"
NUMERIC_FEATURES = ["BMI", "MentHlth", "PhysHlth"]
CATEGORICAL_FEATURES = [c for c in df.columns if c not in NUMERIC_FEATURES + [TARGET]]

# 缺失值检测
missing = df.isna().sum()
print("各列缺失值数量:")
print(missing[missing > 0] if missing.sum() > 0 else "无缺失值")

# 去重前按 1.5 倍 IQR 统计 BMI 异常值，保留这些记录
q1, q3 = df["BMI"].quantile([0.25, 0.75])
iqr = q3 - q1
lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
outlier_count = ((df["BMI"] < lower) | (df["BMI"] > upper)).sum()
print(f"BMI 异常值数量: {outlier_count},占比 {outlier_count / len(df) * 100:.2f}%")

# 查看并删除完全重复的行
rows_before = len(df)
print(df[df.duplicated(keep=False)])
df = df.drop_duplicates().reset_index(drop=True)
rows_after = len(df)
print(f"删除前 {rows_before} 行,删除后 {rows_after} 行,共删除 {rows_before - rows_after} 行 ({(rows_before - rows_after) / rows_before * 100:.2f}%)")
df.to_csv("data/data.csv", index=False)

# 与目标变量的 Spearman 秩相关排序
target_corr = df.corr(method="spearman")[TARGET].drop(TARGET).sort_values(ascending=False)
print("与 Diabetes_binary 的 Spearman 秩相关(从高到低):")
print(target_corr.round(4))

# 分类特征直接检验，数值特征按四分位数分箱后检验
results = []
for feature in CATEGORICAL_FEATURES + NUMERIC_FEATURES:
    values = df[feature]
    feature_type = "分类"
    if feature in NUMERIC_FEATURES:
        values = pd.qcut(values, q=4, duplicates="drop")
        feature_type = "数值(分箱)"
    chi2, p, dof, _ = chi2_contingency(pd.crosstab(values, df[TARGET]))
    results.append({
        "特征": feature, "类型": feature_type, "卡方统计量": round(chi2, 3),
        "自由度": dof, "p值": p, "显著(p<0.05)": "是" if p < 0.05 else "否"
    })

result_df = pd.DataFrame(results).sort_values("卡方统计量", ascending=False)
pd.set_option("display.float_format", lambda x: f"{x:.3e}")
print(result_df.to_string(index=False))
print(f"\n共 {len(result_df)} 个特征,{(result_df['显著(p<0.05)'] == '是').sum()} 个与患病显著相关。")

# 数值型变量描述性统计
numeric = df[NUMERIC_FEATURES]
q1, q3 = numeric.quantile(0.25), numeric.quantile(0.75)
desc = pd.DataFrame({
    "均值": numeric.mean(),
    "标准差": numeric.std(),
    "最小值": numeric.min(),
    "Q1": q1,
    "中位数": numeric.median(),
    "Q3": q3,
    "最大值": numeric.max(),
    "IQR": q3 - q1,
    "偏度": numeric.skew(),
    "峰度": numeric.kurt()
}).round(3)
print("数值型变量描述性统计:")
print(desc.to_string())

# 目标变量描述性统计
counts = df[TARGET].value_counts().sort_index()
print(f"无糖尿病(0): {counts[0]:,} 例,占 {counts[0] / len(df) * 100:.2f}%")
print(f"糖尿病(1):   {counts[1]:,} 例,占 {counts[1] / len(df) * 100:.2f}%")
