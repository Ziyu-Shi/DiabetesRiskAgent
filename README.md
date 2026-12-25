# 知衡 · 糖尿病风险评估 Agent

知衡是一个用健康问卷演示糖尿病风险评估的 Gradio 应用。FT-Transformer 根据 21 项问卷特征给出风险分档。用户还可以查看模型关注的指标、模拟单项输入变化，并追溯饮食、运动和睡眠建议的文献出处。

**[项目官网](https://ziyu-shi.github.io/DiabetesRiskAgent/)** · **[在线体验](https://huggingface.co/spaces/Yukiko-Ziyu/DiabetesRiskAgent)** · **[指南知识库](https://huggingface.co/datasets/Yukiko-Ziyu/DiabetesRiskAgent-knowledge)**

在线演示使用公开的 Hugging Face Space，请使用内置的虚构示例，不要提交真实个人健康信息。需要在自己的电脑上运行时，请按下方步骤安装。首次启动会从 Hugging Face 下载约 96 MB 的检索模型和知识库，之后可离线完成风险评估和生活建议生成，无需重新训练、准备原始 PDF 或配置 API 密钥。

[项目结构](#项目结构) · [快速开始](#快速开始) · [实验结果](#实验结果) · [指南知识库](#指南知识库) · [复现实验](#复现实验) · [绘图](#绘图) · [测试](#测试)

## 项目结构

```text
DiabetesRiskAgent/
├── agent/                                  # Agent 核心逻辑与工具调用
│   ├── __init__.py                         # 包初始化
│   ├── agent.py                            # 指南检索、血糖规则判读与在线/离线 Agent
│   └── risk_model.py                       # FT-Transformer 推理、先验调整、注意力与 What-If 解释
├── data/                                   # 公开 BRFSS 样本及实验折外预测
│   ├── raw_data.csv                        # BRFSS 2015 原始平衡样本（70,692 条）
│   ├── data.csv                            # 去重数据与分层五折编号（69,057 条）
│   └── pred_data.csv                       # 六种模型五折交叉验证折外预测结果
├── docs/                                   # GitHub Pages 项目展示网站
│   ├── index.html                          # 单页项目官网结构与交互式 SVG 架构图
│   ├── styles.css                          # 响应式视觉样式（适配桌面端与移动端）
│   ├── script.js                           # 交互式图表、按需在线体验与静态示例切换
│   └── assets/                             # 官网静态图标与运行截图
│       ├── icons/
│       │   └── favicon.svg                 # 知衡品牌图标
│       └── images/
│           ├── ui-input.png                # 健康信息录入界面截图
│           ├── ui-example-a-risk.png       # 示例 A 风险评估截图（36.6%，较高风险）
│           ├── ui-example-a-advice.png     # 示例 A 生活建议与文献引用截图
│           ├── ui-example-b-risk.png       # 示例 B 风险评估截图（0.3%，低风险）
│           └── ui-example-b-advice.png     # 示例 B 生活建议与文献引用截图
├── knowledge/                              # 指南文献来源与检索评测结果
│   ├── raw/
│   │   └── sources.md                      # 三份指南原始材料来源与页码核查清单
│   ├── retrieval_eval.md                   # Bigram 与 BGE-small-zh 检索对比实验报告
│   └── retrieval_eval.json                 # 20 道评测题逐题排名与得分明细
├── model/                                  # 机器学习与深度学习模型定义
│   ├── __init__.py                         # 模型导出入口
│   ├── FTTransformer.py                    # FT-Transformer 表格模型与注意力提取
│   ├── LogReg.py                           # 逻辑回归模型封装
│   └── MLP.py                              # 多层感知机模型封装
├── plot/                                   # 18 个独立实验与分析绘图脚本
│   ├── 01_plot_bmi_outlier.py              # BMI 箱线图与异常值分布
│   ├── 02_plot_numeric_dist.py             # 数值特征分布
│   ├── 03_plot_categorical_dist.py         # 类别特征分布
│   ├── 04_plot_spearman_heatmap.py         # 特征 Spearman 相关性热力图
│   ├── 05_plot_numeric_groupby_diabetes.py # 数值特征按患病标签分组比较
│   ├── 06_plot_catfeature_diabetes_rate.py # 类别特征各取值患病比例
│   ├── 07_plot_target_distribution.py      # 目标变量类别分布
│   ├── 08_plot_roc_comparison.py           # 六模型合并折外预测 ROC 曲线对比
│   ├── 09_plot_metrics_barplot.py          # 六模型多分类指标柱状图
│   ├── 10_plot_confusion_matrix_ftt.py     # FT-Transformer 混淆矩阵
│   ├── 11_plot_confidence_distribution.py  # 模型预测置信度分布
│   ├── 12_plot_attention_weights.py        # FT-Transformer 全局平均特征注意力权重
│   ├── 13_plot_retrieval_comparison.py     # Bigram 与 BGE 检索指标差值对比
│   ├── 14_plot_prior_adjustment.py         # 先验调整映射、可靠性曲线与 ECE
│   ├── 15_plot_rag_corpus_topics.py        # 知识库 63 条切块主题与文献构成
│   ├── 16_plot_glucose_thresholds.py       # 血糖规则判读区间示意图
│   ├── 17_plot_rag_query_ranks.py          # 检索评测逐题首次命中排名对比
│   └── 18_plot_what_if_population.py       # 群体单项输入变化模拟（What-If）
├── saved_model/                            # 线上部署模型权重与预处理元数据
│   ├── ftt.pt                              # FT-Transformer 训练权重
│   └── meta.json                           # 特征顺序、类别编码、标准化与先验参数
├── tests/                                  # 自动化单元测试
│   ├── test_app.py                         # 表单校验、会话隔离与网页流程测试
│   └── test_retriever.py                   # 血糖边界与指南检索器测试
├── web/                                    # Gradio 交互网页应用
│   ├── __init__.py                         # 包初始化
│   ├── app.py                              # 三步式风险评估与生活建议界面
│   └── styles.css                          # 知衡青绿主题界面样式
├── 01_clean_and_analyse_data.py            # 01：数据清洗、去重与基础统计
├── 02_split_data.py                        # 02：分层五折交叉验证划分
├── 03_run_baseline_model.py                # 03：五种基线模型五折评估
├── 04_run_main_model.py                    # 04：FT-Transformer 五折评估
├── 05_train_final_model.py                 # 05：全量去重数据训练最终部署模型
├── 06_build_knowledge_base.py              # 06：从原始指南 PDF 重建切块与向量索引
├── 07_eval_retriever.py                    # 07：评测 Bigram 与 BGE 指南检索效果
├── 08_run_web_app.py                       # 08：启动知衡本地 Gradio 网页应用
├── 09_run_supplementary_experiments.py     # 09：补充对照实验（编码与早停方案）
├── 10_eval_online_agent.py                 # 10：8 组虚构画像离线/在线 Agent 评测
├── .gitattributes                          # Git 换行与文件属性配置
├── .gitignore                              # 忽略本机环境、原始 PDF、字体与运行缓存
├── README.md                               # 项目说明文档
└── requirements.txt                        # Python 依赖清单
```

## 快速开始

在 Anaconda PowerShell Prompt 或已初始化 Conda 的 PowerShell 中克隆仓库。若已下载并解压项目，直接进入包含 `08_run_web_app.py` 的目录即可。

```powershell
git clone https://github.com/Ziyu-Shi/DiabetesRiskAgent.git
cd DiabetesRiskAgent
```

首次使用时创建 Python 3.10 环境并安装[依赖](requirements.txt)。已有 Python 3.10 的 `ml` 环境时可跳过第一行。若 `ml` 已用于其他 Python 版本，请将创建和激活命令中的环境名一起改为 `ml310`。

```powershell
conda create -n ml python=3.10
conda activate ml
python -m pip install -r requirements.txt
python -m pip check
python 08_run_web_app.py
```

打开 [本地网页](http://127.0.0.1:7860)，点击 **体验示例 A** 或 **体验示例 B**，再依次点击 **查看我的风险评估** 和 **生成我的生活建议**。展开 **查看分析过程与工具结果** 即可核对指南出处和页码。通过 **修改健康信息** 可以调整输入并重新评估。按 `Ctrl+C` 停止服务。

以后打开新终端，只需激活环境并启动网页。默认端口被占用时，可在启动命令后加 `--port 7861`。

```powershell
conda activate ml
python 08_run_web_app.py
```

### 如何理解结果

模型使用美国 BRFSS 2015 横断面问卷数据，预测目标为数据集中的 `Diabetes_binary`。网页按训练样本正类比例和预设的 13.9% 目标先验调整模型分数，以 10% 和 30% 作为演示分档界线。该结果未经中国人群临床校准，不能用于诊断或推断未来一段时间内的发病概率。

BMI 根据身高、体重计算并取整。睡眠与化验结果只用于辅助生成建议。注意力权重和单项输入模拟只能说明模型如何响应输入，不能用于判断因果关系或治疗效果。

## 实验结果

### 风险模型

原始平衡样本共 70,692 条，删除完全重复的记录后剩余 69,057 条。下表使用[折外预测](data/pred_data.csv)，按 `fold_id` 分别计算各测试折的 ROC AUC，再对五折取算术平均。

| 模型 | 五折平均 ROC AUC |
| --- | ---: |
| 逻辑回归 | 0.8128 |
| 随机森林 | 0.8022 |
| XGBoost | 0.8213 |
| MLP | 0.8245 |
| TabNet | 0.8241 |
| FT-Transformer | 0.8257 |

脚本 03 使用外层测试折监控 TabNet 早停，可能使其结果偏乐观。脚本 09 提供使用训练折内部验证集的对照方案。网页加载脚本 05 单独训练的权重，表中数值来自交叉验证。

### 指南检索

两种方法在相同的 63 条原文切块和 20 道自建问题上评测。字符二元组检索（Bigram）有 17 题在前三条结果中命中相关切块，向量检索有 18 题。该测试只衡量检索排序，不能据此判断生成建议的准确性。可直接阅读[实验报告](knowledge/retrieval_eval.md)和[逐题结果](knowledge/retrieval_eval.json)。

## 指南知识库

GitHub 仓库包含 [FT-Transformer 权重和预处理参数](saved_model/)以及[实验数据](data/)。首次运行脚本 08 或 07 时，程序会从 Hugging Face 下载以下固定版本的文件。

| 来源 | 内容 | 本地位置 |
| --- | --- | --- |
| [BAAI/bge-small-zh-v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5/tree/7999e1d3359715c523056ef9478215996d62a620) | 官方中文向量模型及分词器 | `knowledge/models/bge-small-zh-v1.5/` |
| [DiabetesRiskAgent-knowledge](https://huggingface.co/datasets/Yukiko-Ziyu/DiabetesRiskAgent-knowledge/tree/26ea75a060051b1e2c0439fda766e2f7bbbd083d) | 指南切块、归一化向量和索引配置 | `knowledge/chunks.json`、`embeddings.npy`、`index_meta.json` |

文件齐全后再次启动会直接读取本地副本。迁移到离线电脑时，请保留上述文件的目录结构和原始字节。索引使用 SHA-256 核对切块内容，修改换行符也会导致校验失败。

### 从原始 PDF 重建索引（可选）

只有重新提取原文时才需要三份 PDF。按[来源清单](knowledge/raw/sources.md)准备有权使用的材料，放入 `knowledge/raw/`。其中 `dietary_guidelines_2022.pdf` 是按特定版面整理的五页节选。使用其他版本时需要调整裁剪区域，并核对切块与评测题的对应关系。

```powershell
python 06_build_knowledge_base.py
```

脚本 06 会覆盖本地的切块、向量和索引配置，重建后请重启网页。

### 可选的在线大模型模式（DeepSeek 及 OpenAI 兼容接口）

完成风险评估后，可直接在网页中勾选 **使用在线大模型生成个性化建议（支持 DeepSeek 及 OpenAI 兼容接口）**，选择预设服务商（DeepSeek、通义千问、智谱 GLM、OpenAI 或自定义接口）并临时填入你自己的 API Key、接口地址和模型名称。网页端输入的密钥仅用于当次请求，不会被服务器保存，也不会写入工具轨迹；接口地址仅允许 HTTPS 公网域名，所选模型需支持工具调用（Function Calling）。

也可以在本地启动网页前，通过当前 PowerShell 会话设置环境变量作为默认服务。以下写法会提示输入密钥，避免把明文写进命令历史。

```powershell
$env:LLM_API_KEY = [System.Net.NetworkCredential]::new("", (Read-Host "DeepSeek API Key" -AsSecureString)).Password
python 08_run_web_app.py
```

程序优先读取 `LLM_API_KEY`，也支持 `DEEPSEEK_API_KEY`。可通过 `LLM_BASE_URL` 和 `LLM_MODEL` 指定默认服务地址与模型（默认为 DeepSeek `deepseek-chat`），配置见 [make_llm_client](agent/agent.py) 和 [DeepSeek API 文档](https://api-docs.deepseek.com/zh-cn/)。

启用在线大模型后，健康信息、问题和工具结果会发送到所配置的服务，并可能产生费用。请使用虚构示例，避免填写真实敏感信息。不要将密钥写入源码或提交到仓库。启动参数 `--share` 会生成临时公网链接，使用私人密钥时请保持本机访问。

## 复现实验

### 数据与训练

数据来自美国 CDC 的 [BRFSS](https://www.cdc.gov/brfss/)，由 Alex Teboul 整理为 [Diabetes Health Indicators Dataset](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset)。[Kaggle 数据集元数据](https://api.kaggle.com/v1/datasets/view/alexteboul/diabetes-health-indicators-dataset)标注为 CC0。仓库中的 `data/raw_data.csv` 对应原始压缩包里的 `diabetes_binary_5050split_health_indicators_BRFSS2015.csv`。

仓库已包含数据、折外预测和部署权重。**重新运行会覆盖对应文件**。如果只想查看结果或绘图，可以跳过训练。

```powershell
python 01_clean_and_analyse_data.py
python 02_split_data.py
python 03_run_baseline_model.py
python 04_run_main_model.py
python 05_train_final_model.py
```

| 脚本 | 操作和输出 |
| --- | --- |
| 01 | 统计、去重并生成 `data/data.csv` |
| 02 | 在 `data/data.csv` 中写入分层五折编号 `fold_id` |
| 03 | 评估五种基线模型并生成 `data/pred_data.csv` |
| 04 | 读取 03 的输出，写入 FT-Transformer 的折外预测 |
| 05 | 使用 `data/data.csv` 训练部署模型，保存 `saved_model/ftt.pt` 和 `saved_model/meta.json` |

脚本 05 可独立于 03、04 运行，内部划出 5% 样本用于验证。训练集 AUC 仅用于检查训练过程。`--quick` 会将训练限制在 20 轮以内，也会覆盖现有部署模型。

### 补充实验与评测

脚本 09 每次运行一种方案、一个折和一个随机种子，结果写入 `data/supplement/`。可选方案为周期性编码 `ftt_periodic`、线性编码 `ftt_linear` 和内部验证早停 `tabnet_inner`，折号为 0 至 4。

```powershell
python 09_run_supplementary_experiments.py --variant ftt_linear --fold 0 --seed 42
```

运行脚本 07 可重新生成检索报告和逐题结果。

```powershell
python 07_eval_retriever.py
```

脚本 10 需要完整知识库及在线服务密钥。它使用 8 组虚构画像，每组离线评测 1 次、在线评测 3 次，**共 24 次在线评测，每次可能发起多轮付费请求**。工具调用轨迹和回答保存在 `data/supplement/online_agent_eval.json`，默认不提交。

```powershell
python 10_eval_online_agent.py
```

## 绘图

从项目根目录直接运行 [plot](plot/) 下的脚本。每个脚本生成一张 PDF，保存至 `plot/figures/`。中文使用系统安装的微软雅黑，英文使用 Arial 或 Matplotlib 自带的 DejaVu Sans。示例命令只更新 `retrieval_comparison.pdf`。

```powershell
python plot\13_plot_retrieval_comparison.py
```

| 编号 | 主要输入 | 内容 |
| --- | --- | --- |
| 01 | `raw_data.csv` | BMI 箱线图与异常值 |
| 02～07 | `data.csv` | 变量分布、Spearman 相关性、分组比较与目标分布 |
| 08～11 | `pred_data.csv` | 合并折外预测的 ROC 曲线、分类指标、混淆矩阵与置信度 |
| 12、18 | `data.csv`、`saved_model/` | 平均注意力权重与单项输入变化模拟 |
| 13、17 | `knowledge/retrieval_eval.json` | 检索指标与逐题排名 |
| 14 | `pred_data.csv`、`saved_model/` | 先验调整、可靠性曲线与 ECE |
| 15 | `knowledge/chunks.json` | 首次运行 07 或 08 后可查看切块主题与文献构成 |
| 16 | `agent/agent.py` | 血糖规则判读区间 |

运行过脚本 07 或 08 后，可批量生成全部 18 张图。

```powershell
Get-ChildItem plot\??_plot_*.py | Sort-Object Name | ForEach-Object {
    python $_.FullName
    if ($LASTEXITCODE -ne 0) { throw $_.Name }
}
```

## 测试

```powershell
python -m unittest discover -s tests -v
```

测试覆盖表单校验、会话隔离、风险评估、血糖边界、在线与离线流程及检索器。在线流程使用模拟响应，不消耗 API 额度。若本地缺少索引或 BGE 模型，4 项检索集成测试会跳过。请先运行 08 或 07 下载所需文件，再执行完整测试。
