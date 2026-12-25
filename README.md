# 知衡 · 糖尿病风险评估 Agent

知衡是一个用健康问卷演示糖尿病风险评估的 Gradio 应用。FT-Transformer 根据 21 项问卷特征给出风险分档。用户还可以查看模型关注的指标、模拟单项输入变化，并追溯饮食、运动和睡眠建议的文献出处。

**[项目官网](https://ziyu-shi.github.io/DiabetesRiskAgent/)** · **[在线体验](https://huggingface.co/spaces/Yukiko-Ziyu/DiabetesRiskAgent)** · **[指南知识库](https://huggingface.co/datasets/Yukiko-Ziyu/DiabetesRiskAgent-knowledge)** · [检索实验报告](knowledge/retrieval_eval.md)

在线演示使用公开的 Hugging Face Space，请使用内置的虚构示例，不要提交真实个人健康信息。需要在自己的电脑上运行时，请按下方步骤安装。首次启动会从 Hugging Face 下载约 96 MB 的检索模型和知识库，之后可离线完成风险评估和生活建议生成，无需重新训练、准备原始 PDF 或配置 API 密钥。

[快速开始](#快速开始) · [实验结果](#实验结果) · [指南知识库](#指南知识库) · [复现实验](#复现实验) · [绘图](#绘图) · [测试](#测试)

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

### 可选的 DeepSeek 模式

在启动网页前，通过当前 PowerShell 会话设置密钥。以下写法会提示输入密钥，避免把明文写进命令历史。

```powershell
$env:LLM_API_KEY = [System.Net.NetworkCredential]::new("", (Read-Host "DeepSeek API Key" -AsSecureString)).Password
python 08_run_web_app.py
```

程序优先读取 `LLM_API_KEY`，也支持 `DEEPSEEK_API_KEY`。可通过 `LLM_BASE_URL` 和 `LLM_MODEL` 指定服务地址与模型，配置见 [make_llm_client](agent/agent.py) 和 [DeepSeek API 文档](https://api-docs.deepseek.com/zh-cn/)。

勾选 **使用 DeepSeek 生成个性化建议** 后，健康信息、问题和工具结果会发送到配置的服务，并可能产生费用。请使用虚构示例，避免填写真实敏感信息。不要将密钥写入源码或提交到仓库。启动参数 `--share` 会生成临时公网链接，使用私人密钥时请保持本机访问。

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

## 项目结构

| 路径 | 内容 |
| --- | --- |
| [model/](model/) | FT-Transformer、逻辑回归和 MLP 的实现 |
| [saved_model/](saved_model/) | 部署权重、类别编码、特征顺序与标准化参数 |
| [agent/](agent/) | 风险推理、模型解释、血糖规则、指南检索与工具调用 |
| [web/](web/) | Gradio 界面、会话状态与样式 |
| [docs/](docs/) | GitHub Pages 项目展示网站与交互图表 |
| [data/](data/) | BRFSS 平衡样本、去重数据、折号与折外预测 |
| [knowledge/](knowledge/) | 文献来源、检索实验报告与逐题结果 |
| [plot/](plot/) | 18 个独立绘图脚本 |
| [tests/](tests/) | 网页流程与检索测试 |
