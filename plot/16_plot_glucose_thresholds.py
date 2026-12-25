##########################
# 导入依赖
##########################
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# 以脚本路径运行时，将项目根目录加入模块搜索路径
sys.path.insert(0, ".")
from agent.agent import check_glucose

##########################
# 字体与主题
##########################
# 英文和数字使用 Arial，中文使用 Microsoft YaHei
plt.rcParams["font.family"] = ["Arial", "Microsoft YaHei"]

##########################
# 预定义参数
##########################
plt.rcParams["figure.figsize"] = (7.2, 3.35)
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["font.size"] = 12
plt.rcParams["axes.titlesize"] = 13
plt.rcParams["axes.titleweight"] = "bold"
plt.rcParams["axes.titlelocation"] = "left"

low_color, normal_color, borderline_color, diagnostic_color = "#0072B2", "#009E73", "#E69F00", "#D55E00"
# HbA1c 低于诊断阈值不等于正常，使用中性灰
undetermined_color = "#737373"
# 每项化验的输入字段、返回名称、行标题、扫描范围、各区间名称和颜色
panels = [
    ("fasting_glucose", "空腹血糖", "空腹血糖（mmol/L）", (3.3, 8), [("偏低", low_color), ("正常", normal_color), ("空腹血糖受损", borderline_color), ("达到诊断阈值", diagnostic_color)]),
    ("ogtt_2h", "OGTT 2 小时血糖", "OGTT 2 h 血糖（mmol/L）", (4.5, 14.4), [("正常", normal_color), ("糖耐量减低", borderline_color), ("达到诊断阈值", diagnostic_color)]),
    ("hba1c", "糖化血红蛋白", "HbA1c（%）", (4, 9), [("未达到诊断阈值", undetermined_color), ("达到诊断阈值", diagnostic_color)])
]

##########################
# 数据处理
##########################
# 以 0.1 为步长扫描 check_glucose()，由返回文字的变化得到各区间的临界值
thresholds = {}
for key, name, _, (lower, upper), _ in panels:
    values = np.arange(round(lower * 10), round(upper * 10) + 1) / 10
    statuses = [check_glucose({key: value})[name].split("：", 1)[1] for value in values]
    thresholds[key] = [value for value, previous, current in zip(values[1:], statuses, statuses[1:]) if current != previous]

##########################
# 绘图
##########################
fig, axes = plt.subplots(len(panels), 1, layout="constrained")
fig.get_layout_engine().set(h_pad=0.065)
for ax, (key, _, title, _, segments) in zip(axes, panels):
    cuts = thresholds[key]
    intervals = [f"< {cuts[0]:.1f}"]
    intervals.extend(f"[{start:.1f}, {end:.1f})" for start, end in zip(cuts, cuts[1:]))
    intervals.append(f"≥ {cuts[-1]:.1f}")
    ax.set_title(title)
    ax.set_xlim(0, len(segments))
    ax.set_ylim(0, 1)
    ax.set_axis_off()
    # 等宽区块表示不同判读类别，宽度不表示取值范围。
    for i, (interval, (label, color)) in enumerate(zip(intervals, segments, strict=True)):
        edges = [i + 0.012, i + 0.988]
        ax.axvspan(*edges, color=color, alpha=0.09, linewidth=0)
        ax.plot(edges, [0.97, 0.97], color=color, linewidth=2, solid_capstyle="butt")
        ax.text(i + 0.5, 0.66, interval, ha="center", va="center", fontweight="bold", fontsize=13)
        ax.text(i + 0.5, 0.26, label, ha="center", va="center")

##########################
# 保存图片
##########################
Path("plot/figures").mkdir(exist_ok=True)
fig.savefig("plot/figures/glucose_thresholds.pdf")
plt.close(fig)
