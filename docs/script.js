/* ==========================================================================
   知衡 · DiabetesRiskAgent 官网交互脚本
   全部实验指标均复核自 data/pred_data.csv、knowledge/retrieval_eval.json 与 plot/ 脚本
   ========================================================================== */

(function () {
    "use strict";

    var SVG_NS = "http://www.w3.org/2000/svg";
    var HF_LIVE_URL = "https://yukiko-ziyu-diabetesriskagent.hf.space/";

    /* ----------------------------------------------------------------------
       一、真实实验数据与配置
       ---------------------------------------------------------------------- */

    var HERO_STAGES = {
        input: {
            src: "./assets/images/ui-input.png",
            alt: "知衡健康信息录入界面：支持一键填充示例 A 与示例 B",
            caption: "01 · 三页签引导式健康画像录入，内置虚构示例 A / B，一键校验身高体重并换算整数 BMI。"
        },
        risk: {
            src: "./assets/images/ui-example-a-risk.png",
            alt: "知衡风险评估结果界面：展示示例 A 36.6% 较高风险分档与健康摘要",
            caption: "02 · FT-Transformer 输出先验调整后的风险评分与演示分档，同时展示本次健康画像要点。"
        },
        advice: {
            src: "./assets/images/ui-example-a-advice.png",
            alt: "知衡个性化生活方式建议界面：包含风险结论、关注指标与指南文献引用",
            caption: "03 · 输出风险结论、模型重点关注指标、单项输入模拟变化与标注指南出处的饮食运动睡眠建议。"
        }
    };

    var ARCH_NODES = {
        input: {
            tag: "前端交互",
            title: "用户健康信息输入",
            desc: "通过三页签 Gradio 表单采集生理性别、年龄段、身高体重、健康自评、慢病史、日常习惯及社会经济背景共 21 项模型输入；平均睡眠时长与血糖化验（空腹血糖 / OGTT / HbA1c）仅用于辅助判读与生活方式建议，不进入风险模型。",
            path: "web/app.py · build_profile()"
        },
        preprocess: {
            tag: "数据预处理",
            title: "校验、BMI 取整与特征标准化",
            desc: "严格校验数值边界与完整性，按训练一致规则由身高体重计算整数 BMI（12–98）；随后依据 saved_model/meta.json 对 3 项数值特征执行 Z-score 标准化，并将 18 项类别特征映射为离散索引。",
            path: "agent/risk_model.py · preprocess()"
        },
        ftt: {
            tag: "深度学习模型",
            title: "FT-Transformer 风险预测",
            desc: "采用 2 层 8 头多头自注意力结构（d_token=48, d_ffn=128, dropout=0.3），将数值与类别特征统一映射为特征 Token 并与 [CLS] 令牌交互，在 69,057 条去重样本分层五折验证中取得 0.8257 平均 ROC AUC。",
            path: "model/ft_transformer.py · saved_model/ftt.pt"
        },
        explain: {
            tag: "校准与可解释性",
            title: "风险评估与模型解释",
            desc: "先按训练正类比例（50.8%）与预设目标先验（13.9%）调整几率输出演示分档（10% / 30%）；再提取最后一层 [CLS] 特征注意力权重（Top-k），并对 7 项可调整指标执行单项输入替换（What-If）模拟。",
            path: "agent/risk_model.py · assess() & explain()"
        },
        tools: {
            tag: "Agent 工具层",
            title: "领域工具调用与防错隔离",
            desc: "封装 predict_risk、explain_risk、check_glucose 与 search_guideline 四个确定性工具；用户画像和已有风险评估快照由后端程序直接注入工具，不经由大模型抄写传参，杜绝数值幻觉与篡改。",
            path: "agent/agent.py · TOOL_SCHEMAS & call_tool()"
        },
        bge: {
            tag: "中文语义编码",
            title: "BGE 中文向量模型",
            desc: "加载固定版本 BAAI/bge-small-zh-v1.5，仅对检索查询添加官方指令前缀“为这个句子生成表示以用于检索相关文章：”，以 [CLS] 池化输出 512 维 L2 归一化语义向量，支持本地 CPU 离线推理。",
            path: "agent/agent.py · load_embedding_model()"
        },
        kb: {
            tag: "权威知识底座",
            title: "医学指南知识库",
            desc: "汇总《中国糖尿病防治指南（2024版）》31 条、《健康中国行动（2019—2030年）》18 条与《中国居民膳食指南（2022）》14 条共 63 条切块；托管于 Hugging Face 数据集并通过 SHA-256 核对文件完整性。",
            path: "knowledge/chunks.json · embeddings.npy"
        },
        rag: {
            tag: "循证检索",
            title: "RAG 向量检索与出处溯源",
            desc: "以归一化 512 维向量点积计算余弦相似度并返回 Top-k 相关切块。全量 20 题评测 Top-3 命中率 90%（Bigram 为 85%），口语改写 11 题 Top-3 命中率 81.8%（Bigram 为 72.7%），每条证据保留原始文献名与 PDF 页码。",
            path: "agent/agent.py · GuidelineRetriever.search()"
        },
        llm: {
            tag: "双模式编排",
            title: "可选的 DeepSeek 大模型 / 离线固定工作流",
            desc: "默认在无 API 密钥环境下运行确定性离线工作流，根据用户画像动态组装多主题检索词并按模板汇总；配置 LLM_API_KEY 后可勾选启用 DeepSeek，允许最多 8 轮自主工具调用并在服务异常时自动回退至离线模式。",
            path: "agent/agent.py · DiabetesAgent.run()"
        },
        output: {
            tag: "透明交付",
            title: "健康建议输出与工具轨迹",
            desc: "流式返回结构化 Markdown 建议（风险结论、关注指标、单项模拟、化验解读、饮食/运动/睡眠建议及就医提示），附带医疗免责声明，并在前端折叠面板中完整呈现每步工具调用的参数与 JSON 返回值。",
            path: "web/app.py · generate_advice() & render_trace()"
        }
    };

    var MODEL_METRICS = [
        {
            name: "FT-Transformer",
            auc: 0.8257,
            f1: 0.7693,
            recall: 0.8225,
            acc: 0.7492,
            prec: 0.7228,
            folds: [0.8278, 0.8277, 0.8279, 0.8254, 0.8197],
            highlight: true
        },
        {
            name: "MLP",
            auc: 0.8245,
            f1: 0.7639,
            recall: 0.7995,
            acc: 0.7489,
            prec: 0.7314,
            folds: [0.8266, 0.8270, 0.8266, 0.8231, 0.8194],
            highlight: false
        },
        {
            name: "TabNet",
            auc: 0.8241,
            f1: 0.7648,
            recall: 0.8036,
            acc: 0.7489,
            prec: 0.7299,
            folds: [0.8260, 0.8257, 0.8262, 0.8235, 0.8190],
            highlight: false
        },
        {
            name: "XGBoost",
            auc: 0.8213,
            f1: 0.7609,
            recall: 0.7942,
            acc: 0.7463,
            prec: 0.7302,
            folds: [0.8222, 0.8233, 0.8250, 0.8218, 0.8144],
            highlight: false
        },
        {
            name: "逻辑回归",
            auc: 0.8128,
            f1: 0.7263,
            recall: 0.6989,
            acc: 0.7323,
            prec: 0.7560,
            folds: [0.8130, 0.8155, 0.8156, 0.8113, 0.8087],
            highlight: false
        },
        {
            name: "随机森林",
            auc: 0.8022,
            f1: 0.7482,
            recall: 0.7831,
            acc: 0.7321,
            prec: 0.7163,
            folds: [0.8028, 0.8067, 0.8024, 0.8042, 0.7950],
            highlight: false
        }
    ];

    var ROC_CURVES = {
        "FT-Transformer": {
            color: "#1F5B47",
            width: 2.8,
            auc: "0.8257",
            tpr: [0.0, 0.1913, 0.3052, 0.3911, 0.4605, 0.5273, 0.5817, 0.6297, 0.6692, 0.7097, 0.7418, 0.7711, 0.7983, 0.8212, 0.8431, 0.8644, 0.8805, 0.8949, 0.9079, 0.9203, 0.9303, 0.9403, 0.948, 0.9555, 0.9625, 0.9685, 0.9737, 0.9784, 0.9822, 0.9859, 0.9887, 0.9913, 0.9934, 0.9949, 0.9961, 0.9972, 0.998, 0.9988, 0.9995, 0.9998, 1.0]
        },
        "MLP": {
            color: "#3B6F9C",
            width: 1.8,
            auc: "0.8245",
            tpr: [0.0, 0.1879, 0.2992, 0.3878, 0.4604, 0.5236, 0.5808, 0.6283, 0.6681, 0.7045, 0.7375, 0.7694, 0.7956, 0.8207, 0.843, 0.8614, 0.8794, 0.8929, 0.9065, 0.9186, 0.93, 0.9396, 0.9484, 0.9564, 0.9625, 0.9682, 0.9747, 0.9789, 0.9825, 0.9858, 0.9883, 0.9908, 0.9928, 0.9946, 0.996, 0.997, 0.9979, 0.9988, 0.9993, 0.9998, 1.0]
        },
        "TabNet": {
            color: "#7665A4",
            width: 1.7,
            auc: "0.8241",
            tpr: [0.0, 0.181, 0.2969, 0.3855, 0.4629, 0.523, 0.5785, 0.6269, 0.6678, 0.7036, 0.7369, 0.7676, 0.7953, 0.8195, 0.8401, 0.8584, 0.8767, 0.8931, 0.9077, 0.919, 0.9298, 0.9398, 0.9477, 0.9556, 0.9624, 0.9676, 0.9725, 0.9771, 0.9817, 0.9852, 0.9882, 0.9909, 0.9927, 0.9944, 0.9959, 0.9968, 0.9978, 0.9986, 0.9993, 0.9997, 1.0]
        },
        "XGBoost": {
            color: "#C47D2C",
            width: 1.7,
            auc: "0.8213",
            tpr: [0.0, 0.1764, 0.2965, 0.3818, 0.4548, 0.5196, 0.5735, 0.6177, 0.6647, 0.6991, 0.7324, 0.7636, 0.791, 0.814, 0.8371, 0.8572, 0.8754, 0.89, 0.9053, 0.9169, 0.9294, 0.9382, 0.946, 0.9545, 0.9613, 0.9671, 0.9724, 0.9777, 0.9817, 0.9855, 0.9883, 0.9909, 0.9926, 0.9946, 0.9959, 0.9969, 0.9978, 0.9988, 0.9994, 0.9996, 1.0]
        },
        "逻辑回归": {
            color: "#7E8C85",
            width: 1.5,
            auc: "0.8128",
            tpr: [0.0, 0.1661, 0.2767, 0.3639, 0.4367, 0.4982, 0.5519, 0.6037, 0.6481, 0.6875, 0.7207, 0.7513, 0.7801, 0.8026, 0.824, 0.8444, 0.8621, 0.879, 0.8946, 0.9076, 0.9193, 0.9305, 0.9394, 0.9483, 0.9557, 0.9625, 0.9678, 0.9736, 0.9775, 0.9819, 0.9859, 0.9881, 0.9907, 0.9928, 0.9948, 0.9962, 0.9975, 0.9983, 0.9989, 0.9995, 1.0]
        },
        "随机森林": {
            color: "#A7B5AE",
            width: 1.5,
            auc: "0.8022",
            tpr: [0.0, 0.1489, 0.258, 0.3392, 0.4142, 0.4787, 0.5332, 0.5812, 0.6246, 0.6654, 0.6997, 0.7317, 0.7604, 0.7871, 0.8093, 0.8305, 0.8508, 0.867, 0.8824, 0.8961, 0.9086, 0.92, 0.9307, 0.941, 0.949, 0.9559, 0.9625, 0.9683, 0.9734, 0.9778, 0.9813, 0.9846, 0.9881, 0.9903, 0.9925, 0.9944, 0.9961, 0.9974, 0.9986, 0.9993, 1.0]
        }
    };

    var RAG_DATA = {
        all: {
            subtitle: "63 条原文切块 · 20 道评测题（Bigram 命中 17/20，BGE-small-zh 命中 18/20）",
            metrics: [
                { key: "Hit@1", bigram: 0.7000, bge: 0.7000, note: "均为 14/20 题首位命中" },
                { key: "Hit@3", bigram: 0.8500, bge: 0.9000, note: "Bigram 17/20 vs BGE 18/20（+5.0%）" },
                { key: "Recall@3", bigram: 0.7583, bge: 0.7583, note: "前三条覆盖相关切块比例均值" },
                { key: "MRR@5", bigram: 0.7792, bge: 0.7917, note: "首个相关切块倒数排名均值（+0.0125）" }
            ]
        },
        paraphrase: {
            subtitle: "11 道口语与同义改写子集（更能反映日常提问与指南专业术语的语义鸿沟）",
            metrics: [
                { key: "Hit@1", bigram: 0.4545, bge: 0.5455, note: "Bigram 5/11 vs BGE 6/11（+9.1%）" },
                { key: "Hit@3", bigram: 0.7273, bge: 0.8182, note: "Bigram 8/11 vs BGE 9/11（+9.1%）" },
                { key: "Recall@3", bigram: 0.6364, bge: 0.6818, note: "语义检索在口语提问下召回更高（+4.5%）" },
                { key: "MRR@5", bigram: 0.5985, bge: 0.6667, note: "首位相关性排序显著改善（+0.0682）" }
            ]
        }
    };

    var RAG_CASES = {
        Q13: {
            query: "Q13（口语改写）：“经常熬夜睡不够，晚上还老失眠，该怎么办？”",
            bigram: { rank: "第 4 位（Top-3 未中）", ok: false, text: "前三位误返回“多吃蔬果奶类”“成年人 BMI 分类”“身体活动与慢病预防”。" },
            bge: { rank: "第 1 位命中", ok: true, text: "首位精准命中 hc2019_13《成人睡眠时长、规律作息与睡眠问题处理》（PDF 第 43-44 页）。" }
        },
        Q09: {
            query: "Q09（口语改写）：“我有糖尿病，坐办公室多久该起身活动一下？”",
            bigram: { rank: "第 3 位命中", ok: false, text: "前两位偏离至一般慢病活动与高危人群判定，第 3 位才命中“打断久坐”。" },
            bge: { rank: "第 1 位命中", ok: true, text: "首位命中 dm2024_21《有氧运动、抗阻练习及减少静坐》（PDF 第 19 页）。" }
        },
        Q05: {
            query: "Q05（口语改写）：“白米饭里能掺什么豆子？一天吃多少全谷物合适？”",
            bigram: { rank: "第 2 位命中", ok: false, text: "第 1 位被字面重叠的“蔬果摄入与蔬菜烹饪”占据，相关切块排在第 2 位。" },
            bge: { rank: "第 1 位命中", ok: true, text: "首位命中 diet2022_11《全谷物和杂豆与主食搭配、坚果摄入》（PDF 第 4 页）。" }
        }
    };

    var PRIOR_POINTS = {
        raw: [[0.0431, 0.0079], [0.1477, 0.027], [0.2495, 0.0454], [0.3508, 0.0702], [0.4497, 0.1075], [0.5502, 0.1507], [0.6503, 0.2159], [0.7503, 0.3013], [0.8465, 0.4409], [0.918, 0.6026]],
        cal: [[0.0326, 0.0307], [0.1458, 0.1367], [0.2463, 0.2372], [0.3466, 0.321], [0.4468, 0.4186], [0.5466, 0.5245], [0.6406, 0.5938], [0.7207, 0.7734]]
    };

    var WHAT_IF_POP = [
        { label: "血压控制到正常", n: "39,447", median: -9.92, p25: -12.6, p75: -7.23, p5: -16.92, p95: -2.88 },
        { label: "胆固醇控制到正常", n: "36,692", median: -7.81, p25: -11.44, p75: -4.39, p5: -18.06, p95: -1.26 },
        { label: "BMI 降到 24", n: "54,625", median: -7.29, p25: -16.79, p75: -2.4, p5: -27.63, p95: -0.23 },
        { label: "每天吃蔬菜", n: "14,908", median: -0.80, p25: -1.74, p75: -0.02, p5: -3.18, p95: 0.94 },
        { label: "开始规律运动", n: "20,960", median: -0.44, p25: -0.9, p75: -0.04, p5: -1.72, p95: 0.42 },
        { label: "每天吃水果", n: "27,232", median: -0.05, p25: -0.67, p75: 0.45, p5: -2.2, p95: 1.95 },
        { label: "不再大量饮酒", n: "3,005", median: 4.66, p25: 1.14, p75: 11.26, p5: 0.08, p95: 19.44 }
    ];

    var GLOBAL_ATTENTION = [
        { cn: "性别 (Sex)", weight: 0.0698 },
        { cn: "教育程度 (Education)", weight: 0.0583 },
        { cn: "自评健康 (GenHlth)", weight: 0.0559 },
        { cn: "近 30 天运动 (PhysActivity)", weight: 0.0536 },
        { cn: "年龄段 (Age)", weight: 0.0532 },
        { cn: "高胆固醇 (HighChol)", weight: 0.0521 },
        { cn: "每天吃水果 (Fruits)", weight: 0.0504 },
        { cn: "近 5 年查胆固醇 (CholCheck)", weight: 0.0503 },
        { cn: "高血压 (HighBP)", weight: 0.0478 },
        { cn: "冠心病/心梗史", weight: 0.0457 }
    ];

    var EXAMPLES = {
        A: {
            score: "36.6%",
            pct: 36.6,
            raw: "78.7%",
            level: "较高风险",
            tone: "high",
            facts: [
                { k: "基本画像", v: "男 · 55-59 岁 · BMI 30" },
                { k: "总体健康自评", v: "一般（不适 10 天/月）" },
                { k: "睡眠与运动", v: "每晚 5.5 小时 · 无规律运动" },
                { k: "慢病史与化验", v: "高血压、高胆固醇 · 空腹血糖 6.5 mmol/L" }
            ],
            attention: [
                "教育程度（高中毕业，权重 0.099）",
                "年龄段（55-59 岁，权重 0.078）",
                "近 5 年查过胆固醇（是，权重 0.075）",
                "BMI（30，权重 0.057）"
            ],
            whatif: [
                "血压指标替换（1 → 0）：模型估计 36.6% → 24.3%（−12.2 百分点）",
                "胆固醇指标替换（1 → 0）：模型估计 36.6% → 24.7%（−11.9 百分点）",
                "BMI 替换（30 → 24）：模型估计 36.6% → 25.5%（−11.1 百分点）"
            ],
            glucose: "空腹血糖 6.5 mmol/L 处于空腹血糖受损范围，依据《中国糖尿病防治指南（2024版）》第 5 页提示需结合 OGTT 评估糖尿病前期，并建议尽早就医检查。",
            citations: "检索命中《中国糖尿病防治指南（2024版）》第 5 / 7 / 18 页、《中国居民膳食指南（2022）》第 1 / 2 / 4 页及《健康中国行动》第 31 / 43-44 页。",
            shots: {
                risk: {
                    src: "./assets/images/ui-example-a-risk.png",
                    alt: "示例 A 风险评估截图：36.6% 较高风险",
                    caption: "示例 A 风险评估界面真实截图：展示 36.6% 较高风险分档、BMI 30 与每晚睡眠 5.5 小时摘要。"
                },
                advice: {
                    src: "./assets/images/ui-example-a-advice.png",
                    alt: "示例 A 个性化生活建议截图",
                    caption: "示例 A 生活方式建议真实截图：完整呈现风险结论、模型重点关注指标、单项输入模拟变化与带指南出处的饮食运动建议。"
                }
            }
        },
        B: {
            score: "0.3%",
            pct: 0.3,
            raw: "1.6%",
            level: "低风险",
            tone: "low",
            facts: [
                { k: "基本画像", v: "女 · 25-29 岁 · BMI 20" },
                { k: "总体健康自评", v: "很好（身体不适 0 天/月）" },
                { k: "睡眠与运动", v: "每晚 7.5 小时 · 近 30 天有运动" },
                { k: "慢病史与化验", v: "无三高及慢病史 · 未填化验结果" }
            ],
            attention: [
                "吸烟史（否，权重 0.111）",
                "自评健康（很好，权重 0.099）",
                "因费用未就医（否，权重 0.081）",
                "教育程度（本科及以上，权重 0.069）"
            ],
            whatif: [
                "全部预设可调整生活方式指标均已处于健康水平，无待替换的单项模拟项（what_if 为空）。"
            ],
            glucose: "未提供血糖或糖化血红蛋白化验数据；建议保持良好习惯并定期体检关注血糖、血压与血脂变化。",
            citations: "检索命中《中国居民膳食指南（2022）》全谷物与杂豆（PDF 第 4 页）、吃动平衡（PDF 第 1 页）及《健康中国行动》成人 7～8 小时睡眠建议（PDF 第 43-44 页）。",
            shots: {
                risk: {
                    src: "./assets/images/ui-example-b-risk.png",
                    alt: "示例 B 风险评估截图：0.3% 低风险",
                    caption: "示例 B 风险评估界面真实截图（采自 Hugging Face 在线应用）：展示 0.3% 低风险分档与健康画像摘要。"
                },
                advice: {
                    src: "./assets/images/ui-example-b-advice.png",
                    alt: "示例 B 生活方式建议截图",
                    caption: "示例 B 离线工作流建议真实截图：呈现 0.3% 低风险结论、Top-4 关注特征、指南原文引用页码及免责声明。"
                }
            }
        }
    };

    /* ----------------------------------------------------------------------
       二、SVG 辅助创建函数
       ---------------------------------------------------------------------- */

    function svgEl(tag, attrs, text) {
        var el = document.createElementNS(SVG_NS, tag);
        if (attrs) {
            Object.keys(attrs).forEach(function (k) {
                el.setAttribute(k, String(attrs[k]));
            });
        }
        if (text !== undefined) {
            el.textContent = text;
        }
        return el;
    }

    function clearEl(el) {
        while (el.firstChild) {
            el.removeChild(el.firstChild);
        }
    }

    function showTooltip(tooltip, stage, evt, html) {
        var rect = stage.getBoundingClientRect();
        var x = evt.clientX - rect.left;
        var y = evt.clientY - rect.top - 12;
        x = Math.max(90, Math.min(rect.width - 90, x));
        y = Math.max(46, y);
        tooltip.innerHTML = html;
        tooltip.style.left = x + "px";
        tooltip.style.top = y + "px";
        tooltip.classList.add("is-visible");
        tooltip.setAttribute("aria-hidden", "false");
    }

    function hideTooltip(tooltip) {
        tooltip.classList.remove("is-visible");
        tooltip.setAttribute("aria-hidden", "true");
    }

    /* ----------------------------------------------------------------------
       三、导航栏滚动监听与移动端抽屉
       ---------------------------------------------------------------------- */

    function initNavigation() {
        var toggle = document.getElementById("navToggle");
        var mobileNav = document.getElementById("mobileNav");
        var navLinks = Array.prototype.slice.call(document.querySelectorAll('.site-nav a[href^="#"], .mobile-nav a[href^="#"]'));
        var sectionIds = ["overview", "features", "architecture", "results", "demo"];
        var sections = sectionIds.map(function (id) { return document.getElementById(id); }).filter(Boolean);

        if (toggle && mobileNav) {
            toggle.addEventListener("click", function () {
                var open = mobileNav.classList.toggle("is-open");
                toggle.setAttribute("aria-expanded", String(open));
                toggle.setAttribute("aria-label", open ? "收起导航菜单" : "展开导航菜单");
            });

            mobileNav.querySelectorAll("a").forEach(function (a) {
                a.addEventListener("click", function () {
                    mobileNav.classList.remove("is-open");
                    toggle.setAttribute("aria-expanded", "false");
                });
            });
        }

        function setActive(id) {
            navLinks.forEach(function (a) {
                a.classList.toggle("is-active", a.getAttribute("href") === "#" + id);
            });
        }

        if ("IntersectionObserver" in window && sections.length) {
            var observer = new IntersectionObserver(function (entries) {
                entries.forEach(function (entry) {
                    if (entry.isIntersecting) {
                        setActive(entry.target.id);
                    }
                });
            }, { rootMargin: "-28% 0px -58% 0px", threshold: 0.01 });

            sections.forEach(function (sec) { observer.observe(sec); });
        }
    }

    /* ----------------------------------------------------------------------
       四、首屏真实产品多阶段预览与大图灯箱
       ---------------------------------------------------------------------- */

    var openLightbox = function () {};

    function initLightbox() {
        var box = document.getElementById("lightbox");
        var img = document.getElementById("lightboxImg");
        var caption = document.getElementById("lightboxCaption");
        var closeBtn = document.getElementById("lightboxClose");

        openLightbox = function (src, alt, text) {
            img.src = src;
            img.alt = alt;
            caption.textContent = text || alt;
            box.hidden = false;
            document.body.style.overflow = "hidden";
            closeBtn.focus();
        };

        function close() {
            box.hidden = true;
            document.body.style.overflow = "";
        }

        closeBtn.addEventListener("click", close);
        box.addEventListener("click", function (evt) {
            if (evt.target === box) {
                close();
            }
        });
        document.addEventListener("keydown", function (evt) {
            if (evt.key === "Escape" && !box.hidden) {
                close();
            }
        });
    }

    function initHeroStage() {
        var img = document.getElementById("heroStageImg");
        var caption = document.getElementById("heroStageCaption");
        var zoomBtn = document.getElementById("heroZoomBtn");
        var tabs = document.querySelectorAll(".stage-tab");
        var currentKey = "input";

        function selectStage(key) {
            var cfg = HERO_STAGES[key];
            if (!cfg) { return; }
            currentKey = key;
            img.src = cfg.src;
            img.alt = cfg.alt;
            caption.textContent = cfg.caption;
            tabs.forEach(function (btn) {
                var active = btn.getAttribute("data-stage") === key;
                btn.classList.toggle("is-active", active);
                btn.setAttribute("aria-selected", String(active));
            });
        }

        tabs.forEach(function (btn) {
            btn.addEventListener("click", function () {
                selectStage(btn.getAttribute("data-stage"));
            });
        });

        function zoomCurrent() {
            var cfg = HERO_STAGES[currentKey];
            openLightbox(cfg.src, cfg.alt, cfg.caption);
        }

        img.addEventListener("click", zoomCurrent);
        zoomBtn.addEventListener("click", zoomCurrent);
    }

    /* ----------------------------------------------------------------------
       五、技术架构交互检查器
       ---------------------------------------------------------------------- */

    function initArchitecture() {
        var nodes = document.querySelectorAll(".arch-node");
        var tagEl = document.getElementById("inspectorTag");
        var titleEl = document.getElementById("inspectorTitle");
        var descEl = document.getElementById("inspectorDesc");
        var pathEl = document.getElementById("inspectorPath");

        function activate(key) {
            var data = ARCH_NODES[key];
            if (!data) { return; }
            nodes.forEach(function (n) {
                n.classList.toggle("is-active", n.getAttribute("data-node") === key);
            });
            tagEl.textContent = data.tag;
            titleEl.textContent = data.title;
            descEl.textContent = data.desc;
            pathEl.textContent = data.path;
        }

        nodes.forEach(function (node) {
            var key = node.getAttribute("data-node");
            node.addEventListener("click", function () { activate(key); });
            node.addEventListener("mouseenter", function () { activate(key); });
            node.addEventListener("keydown", function (evt) {
                if (evt.key === "Enter" || evt.key === " ") {
                    evt.preventDefault();
                    activate(key);
                }
            });
        });
    }

    /* ----------------------------------------------------------------------
       六、交互式模型性能图表（柱状图 + ROC 曲线）
       ---------------------------------------------------------------------- */

    function initModelChart() {
        var svg = document.getElementById("modelChartSvg");
        var stage = document.getElementById("modelChartStage");
        var tooltip = document.getElementById("modelTooltip");
        var sub = document.getElementById("modelChartSub");
        var tabs = document.querySelectorAll("#modelMetricTabs .seg-btn");

        var metricMeta = {
            auc: { label: "五折平均 ROC AUC", min: 0.78, max: 0.835, ticks: [0.78, 0.79, 0.80, 0.81, 0.82, 0.83], desc: "按 fold_id 分别计算各测试折 ROC AUC 并取五折算术平均" },
            f1: { label: "五折平均 F1-Score", min: 0.70, max: 0.785, ticks: [0.70, 0.72, 0.74, 0.76, 0.78], desc: "基于 0.5 阈值在五折测试集上计算的 F1 分数均值" },
            recall: { label: "五折平均 Recall（召回率）", min: 0.65, max: 0.85, ticks: [0.65, 0.70, 0.75, 0.80, 0.85], desc: "FT-Transformer 对正类样本的召回能力最高（0.8225）" },
            acc: { label: "五折平均 Accuracy（准确率）", min: 0.71, max: 0.76, ticks: [0.71, 0.72, 0.73, 0.74, 0.75, 0.76], desc: "去重平衡样本（N = 69,057）上的五折平均分类准确率" },
            roc: { label: "ROC 曲线对比", desc: "6 种模型合并折外预测的 ROC 曲线（FPR vs TPR）" }
        };

        function renderBarChart(metricKey) {
            clearEl(svg);
            var meta = metricMeta[metricKey];
            sub.textContent = meta.desc;

            var sorted = MODEL_METRICS.slice().sort(function (a, b) { return b[metricKey] - a[metricKey]; });
            var padL = 122;
            var padR = 64;
            var padT = 18;
            var padB = 34;
            var plotW = 560 - padL - padR;
            var plotH = 288 - padT - padB;
            var rowH = plotH / sorted.length;

            meta.ticks.forEach(function (t) {
                var x = padL + ((t - meta.min) / (meta.max - meta.min)) * plotW;
                svg.appendChild(svgEl("line", { x1: x, y1: padT, x2: x, y2: padT + plotH, stroke: "#E6EFEA", "stroke-width": 1 }));
                svg.appendChild(svgEl("text", { x: x, y: padT + plotH + 18, "text-anchor": "middle", fill: "#6C8076", "font-size": 11 }, t.toFixed(2)));
            });

            svg.appendChild(svgEl("line", { x1: padL, y1: padT, x2: padL, y2: padT + plotH, stroke: "#B6CABD", "stroke-width": 1.2 }));

            sorted.forEach(function (m, idx) {
                var val = m[metricKey];
                var yCenter = padT + idx * rowH + rowH / 2;
                var barH = 22;
                var barW = Math.max(8, ((val - meta.min) / (meta.max - meta.min)) * plotW);
                var fill = m.highlight ? "#1F5B47" : "#9BB8AA";

                var g = svgEl("g", { style: "cursor:pointer" });
                g.appendChild(svgEl("rect", { x: padL, y: yCenter - barH / 2, width: plotW, height: barH, rx: 5, fill: "#F2F6F3" }));
                g.appendChild(svgEl("rect", { x: padL, y: yCenter - barH / 2, width: barW, height: barH, rx: 5, fill: fill }));
                g.appendChild(svgEl("text", {
                    x: padL - 10,
                    y: yCenter + 4,
                    "text-anchor": "end",
                    fill: m.highlight ? "#163B2F" : "#445A50",
                    "font-size": 12.5,
                    "font-weight": m.highlight ? "700" : "500"
                }, m.name));
                g.appendChild(svgEl("text", {
                    x: padL + barW + 8,
                    y: yCenter + 4,
                    fill: m.highlight ? "#1F5B47" : "#52685E",
                    "font-size": 12,
                    "font-weight": m.highlight ? "700" : "600"
                }, val.toFixed(4)));

                g.addEventListener("mousemove", function (evt) {
                    var html = "<strong>" + m.name + "</strong>" +
                        "ROC AUC: " + m.auc.toFixed(4) + "<br>" +
                        "F1: " + m.f1.toFixed(4) + " · Recall: " + m.recall.toFixed(4) + "<br>" +
                        "Acc: " + m.acc.toFixed(4) + " · Prec: " + m.prec.toFixed(4);
                    if (metricKey === "auc") {
                        html += "<br>五折: " + m.folds.map(function (v) { return v.toFixed(4); }).join(" / ");
                    }
                    showTooltip(tooltip, stage, evt, html);
                });
                g.addEventListener("mouseleave", function () { hideTooltip(tooltip); });
                svg.appendChild(g);
            });
        }

        function renderRocChart() {
            clearEl(svg);
            sub.textContent = metricMeta.roc.desc;

            var padL = 52;
            var padR = 175;
            var padT = 18;
            var padB = 38;
            var plotW = 560 - padL - padR;
            var plotH = 288 - padT - padB;
            var ticks = [0, 0.2, 0.4, 0.6, 0.8, 1.0];

            ticks.forEach(function (t) {
                var x = padL + t * plotW;
                var y = padT + (1 - t) * plotH;
                svg.appendChild(svgEl("line", { x1: x, y1: padT, x2: x, y2: padT + plotH, stroke: "#E6EFEA", "stroke-width": 1 }));
                svg.appendChild(svgEl("line", { x1: padL, y1: y, x2: padL + plotW, y2: y, stroke: "#E6EFEA", "stroke-width": 1 }));
                svg.appendChild(svgEl("text", { x: x, y: padT + plotH + 17, "text-anchor": "middle", fill: "#6C8076", "font-size": 10.5 }, t.toFixed(1)));
                svg.appendChild(svgEl("text", { x: padL - 8, y: y + 4, "text-anchor": "end", fill: "#6C8076", "font-size": 10.5 }, t.toFixed(1)));
            });

            svg.appendChild(svgEl("line", { x1: padL, y1: padT + plotH, x2: padL + plotW, y2: padT, stroke: "#B8C7BE", "stroke-width": 1.2, "stroke-dasharray": "4 4" }));
            svg.appendChild(svgEl("rect", { x: padL, y: padT, width: plotW, height: plotH, fill: "none", stroke: "#B6CABD", "stroke-width": 1.2 }));

            svg.appendChild(svgEl("text", { x: padL + plotW / 2, y: 282, "text-anchor": "middle", fill: "#52685E", "font-size": 11.5 }, "False Positive Rate (FPR)"));
            svg.appendChild(svgEl("text", { x: 14, y: padT + plotH / 2, "text-anchor": "middle", fill: "#52685E", "font-size": 11.5, transform: "rotate(-90 14 " + (padT + plotH / 2) + ")" }, "True Positive Rate (TPR)"));

            var names = ["随机森林", "逻辑回归", "XGBoost", "TabNet", "MLP", "FT-Transformer"];
            names.forEach(function (name) {
                var curve = ROC_CURVES[name];
                var d = curve.tpr.map(function (tpr, i) {
                    var fpr = i / (curve.tpr.length - 1);
                    var x = padL + fpr * plotW;
                    var y = padT + (1 - tpr) * plotH;
                    return (i === 0 ? "M" : "L") + x.toFixed(1) + " " + y.toFixed(1);
                }).join(" ");
                svg.appendChild(svgEl("path", { d: d, fill: "none", stroke: curve.color, "stroke-width": curve.width, "stroke-linejoin": "round" }));
            });

            var legendOrder = ["FT-Transformer", "MLP", "TabNet", "XGBoost", "逻辑回归", "随机森林"];
            legendOrder.forEach(function (name, i) {
                var c = ROC_CURVES[name];
                var ly = padT + 14 + i * 28;
                var lx = padL + plotW + 16;
                svg.appendChild(svgEl("line", { x1: lx, y1: ly, x2: lx + 18, y2: ly, stroke: c.color, "stroke-width": c.width }));
                svg.appendChild(svgEl("text", {
                    x: lx + 24,
                    y: ly + 4,
                    fill: name === "FT-Transformer" ? "#163B2F" : "#52685E",
                    "font-size": 11.5,
                    "font-weight": name === "FT-Transformer" ? "700" : "500"
                }, name + " (" + c.auc + ")"));
            });
        }

        tabs.forEach(function (btn) {
            btn.addEventListener("click", function () {
                var m = btn.getAttribute("data-metric");
                tabs.forEach(function (b) {
                    var active = b === btn;
                    b.classList.toggle("is-active", active);
                    b.setAttribute("aria-selected", String(active));
                });
                hideTooltip(tooltip);
                if (m === "roc") {
                    renderRocChart();
                } else {
                    renderBarChart(m);
                }
            });
        });

        renderBarChart("auc");
    }

    /* ----------------------------------------------------------------------
       七、指南 RAG 检索性能交互图表与口语案例对比
       ---------------------------------------------------------------------- */

    function initRagChart() {
        var svg = document.getElementById("ragChartSvg");
        var stage = document.getElementById("ragChartStage");
        var tooltip = document.getElementById("ragTooltip");
        var sub = document.getElementById("ragChartSub");
        var tabs = document.querySelectorAll("#ragSubsetTabs .seg-btn");

        function render(subsetKey) {
            clearEl(svg);
            var cfg = RAG_DATA[subsetKey];
            sub.textContent = cfg.subtitle;

            var padL = 44;
            var padR = 16;
            var padT = 32;
            var padB = 34;
            var plotW = 500 - padL - padR;
            var plotH = 250 - padT - padB;
            var ticks = [0, 0.25, 0.5, 0.75, 1.0];

            // 图例
            svg.appendChild(svgEl("rect", { x: padL, y: 6, width: 11, height: 11, rx: 2, fill: "#A3B8AD" }));
            svg.appendChild(svgEl("text", { x: padL + 16, y: 15.5, fill: "#52685E", "font-size": 11.5 }, "Bigram 字符二元组"));
            svg.appendChild(svgEl("rect", { x: padL + 136, y: 6, width: 11, height: 11, rx: 2, fill: "#1F5B47" }));
            svg.appendChild(svgEl("text", { x: padL + 152, y: 15.5, fill: "#163B2F", "font-size": 11.5, "font-weight": "700" }, "BGE-small-zh 向量检索"));

            ticks.forEach(function (t) {
                var y = padT + (1 - t) * plotH;
                svg.appendChild(svgEl("line", { x1: padL, y1: y, x2: padL + plotW, y2: y, stroke: "#E6EFEA", "stroke-width": 1 }));
                svg.appendChild(svgEl("text", { x: padL - 8, y: y + 4, "text-anchor": "end", fill: "#6C8076", "font-size": 10.5 }, Math.round(t * 100) + "%"));
            });
            svg.appendChild(svgEl("line", { x1: padL, y1: padT + plotH, x2: padL + plotW, y2: padT + plotH, stroke: "#B6CABD", "stroke-width": 1.2 }));

            var groupW = plotW / cfg.metrics.length;
            var barW = 28;
            var gap = 8;

            cfg.metrics.forEach(function (item, idx) {
                var cx = padL + idx * groupW + groupW / 2;
                var h1 = item.bigram * plotH;
                var h2 = item.bge * plotH;
                var x1 = cx - barW - gap / 2;
                var x2 = cx + gap / 2;

                var g = svgEl("g", { style: "cursor:pointer" });
                g.appendChild(svgEl("rect", { x: x1, y: padT + plotH - h1, width: barW, height: h1, rx: 4, fill: "#A3B8AD" }));
                g.appendChild(svgEl("rect", { x: x2, y: padT + plotH - h2, width: barW, height: h2, rx: 4, fill: "#1F5B47" }));

                g.appendChild(svgEl("text", { x: x1 + barW / 2, y: padT + plotH - h1 - 5, "text-anchor": "middle", fill: "#52685E", "font-size": 10.5, "font-weight": "600" }, (item.bigram * 100).toFixed(1) + "%"));
                g.appendChild(svgEl("text", { x: x2 + barW / 2, y: padT + plotH - h2 - 5, "text-anchor": "middle", fill: "#1F5B47", "font-size": 10.5, "font-weight": "700" }, (item.bge * 100).toFixed(1) + "%"));

                g.appendChild(svgEl("text", { x: cx, y: padT + plotH + 20, "text-anchor": "middle", fill: "#182F27", "font-size": 12, "font-weight": "600" }, item.key));

                g.addEventListener("mousemove", function (evt) {
                    var delta = ((item.bge - item.bigram) * 100).toFixed(1);
                    var sign = Number(delta) > 0 ? "+" : "";
                    var html = "<strong>" + item.key + "（" + (subsetKey === "all" ? "全量 20 题" : "口语改写 11 题") + "）</strong>" +
                        "Bigram: " + (item.bigram * 100).toFixed(1) + "% · BGE: " + (item.bge * 100).toFixed(1) + "% (" + sign + delta + "%)<br>" +
                        item.note;
                    showTooltip(tooltip, stage, evt, html);
                });
                g.addEventListener("mouseleave", function () { hideTooltip(tooltip); });
                svg.appendChild(g);
            });
        }

        tabs.forEach(function (btn) {
            btn.addEventListener("click", function () {
                var key = btn.getAttribute("data-subset");
                tabs.forEach(function (b) {
                    var active = b === btn;
                    b.classList.toggle("is-active", active);
                    b.setAttribute("aria-selected", String(active));
                });
                hideTooltip(tooltip);
                render(key);
            });
        });

        render("all");

        // 口语检索案例切换
        var caseBtns = document.querySelectorAll("#ragCaseTabs .case-pill");
        var queryEl = document.getElementById("ragCaseQuery");
        var compareEl = document.getElementById("ragCaseCompare");

        function renderCase(id) {
            var c = RAG_CASES[id];
            if (!c) { return; }
            queryEl.textContent = c.query;
            compareEl.innerHTML =
                '<div class="case-box"><div class="case-box-head"><span>Bigram 词法检索</span><span class="case-rank-miss">' + c.bigram.rank + '</span></div><div>' + c.bigram.text + '</div></div>' +
                '<div class="case-box is-win"><div class="case-box-head"><span>BGE-small-zh 向量</span><span class="case-rank-ok">' + c.bge.rank + '</span></div><div>' + c.bge.text + '</div></div>';
            caseBtns.forEach(function (b) {
                b.classList.toggle("is-active", b.getAttribute("data-case") === id);
            });
        }

        caseBtns.forEach(function (b) {
            b.addEventListener("click", function () { renderCase(b.getAttribute("data-case")); });
        });
        renderCase("Q13");
    }

    /* ----------------------------------------------------------------------
       八、深度分析图谱（先验调整 / 群体单项模拟 / 全局注意力）
       ---------------------------------------------------------------------- */

    function initDeepDive() {
        var svg = document.getElementById("deepdiveSvg");
        var notes = document.getElementById("deepdiveNotes");
        var tabs = document.querySelectorAll("#deepdiveTabs .seg-btn");

        function renderPrior() {
            clearEl(svg);
            var padL = 56;
            var padR = 24;
            var padT = 34;
            var padB = 42;
            var plotW = 600 - padL - padR;
            var plotH = 280 - padT - padB;
            var ticks = [0, 0.25, 0.5, 0.75, 1.0];

            svg.appendChild(svgEl("line", { x1: padL, y1: 14, x2: padL + 20, y2: 14, stroke: "#8D9B93", "stroke-width": 2 }));
            svg.appendChild(svgEl("text", { x: padL + 26, y: 18, fill: "#52685E", "font-size": 11.5 }, "调整前（原始模型分，ECE = 0.260）"));
            svg.appendChild(svgEl("line", { x1: padL + 240, y1: 14, x2: padL + 260, y2: 14, stroke: "#1F5B47", "stroke-width": 2.5 }));
            svg.appendChild(svgEl("text", { x: padL + 266, y: 18, fill: "#163B2F", "font-size": 11.5, "font-weight": "700" }, "先验调整后（目标先验 13.9%，ECE = 0.009）"));

            ticks.forEach(function (t) {
                var x = padL + t * plotW;
                var y = padT + (1 - t) * plotH;
                svg.appendChild(svgEl("line", { x1: x, y1: padT, x2: x, y2: padT + plotH, stroke: "#E6EFEA", "stroke-width": 1 }));
                svg.appendChild(svgEl("line", { x1: padL, y1: y, x2: padL + plotW, y2: y, stroke: "#E6EFEA", "stroke-width": 1 }));
                svg.appendChild(svgEl("text", { x: x, y: padT + plotH + 17, "text-anchor": "middle", fill: "#6C8076", "font-size": 10.5 }, Math.round(t * 100) + "%"));
                svg.appendChild(svgEl("text", { x: padL - 8, y: y + 4, "text-anchor": "end", fill: "#6C8076", "font-size": 10.5 }, Math.round(t * 100) + "%"));
            });

            svg.appendChild(svgEl("line", { x1: padL, y1: padT + plotH, x2: padL + plotW, y2: padT, stroke: "#BAC8BF", "stroke-width": 1.3, "stroke-dasharray": "5 4" }));
            svg.appendChild(svgEl("rect", { x: padL, y: padT, width: plotW, height: plotH, fill: "none", stroke: "#B6CABD", "stroke-width": 1.2 }));

            function drawSeries(pts, color, width, r) {
                var d = pts.map(function (p, i) {
                    var x = padL + p[0] * plotW;
                    var y = padT + (1 - p[1]) * plotH;
                    return (i === 0 ? "M" : "L") + x.toFixed(1) + " " + y.toFixed(1);
                }).join(" ");
                svg.appendChild(svgEl("path", { d: d, fill: "none", stroke: color, "stroke-width": width }));
                pts.forEach(function (p) {
                    svg.appendChild(svgEl("circle", { cx: padL + p[0] * plotW, cy: padT + (1 - p[1]) * plotH, r: r, fill: color, stroke: "#FFFFFF", "stroke-width": 1.4 }));
                });
            }

            drawSeries(PRIOR_POINTS.raw, "#8D9B93", 2, 4);
            drawSeries(PRIOR_POINTS.cal, "#1F5B47", 2.5, 4.5);

            svg.appendChild(svgEl("text", { x: padL + plotW / 2, y: 274, "text-anchor": "middle", fill: "#52685E", "font-size": 11.5 }, "组内平均估计概率"));
            svg.appendChild(svgEl("text", { x: 16, y: padT + plotH / 2, "text-anchor": "middle", fill: "#52685E", "font-size": 11.5, transform: "rotate(-90 16 " + (padT + plotH / 2) + ")" }, "加权实际患病比例"));

            notes.innerHTML =
                "<h4>为什么需要做先验调整？</h4>" +
                "<ul>" +
                "<li>BRFSS 平衡训练集中糖尿病正类占比达 <strong>50.8%</strong>，直接输出的原始模型分数会系统性高估一般人群水平。</li>" +
                "<li>系统采用先验几率修正，将基准比例映射至 <strong>13.9%</strong> 目标先验：原始分 0.42 对应调整后 10%，原始分 0.73 对应调整后 30%。</li>" +
                "<li>在加权折外可靠性检验中，预期校准误差（ECE）由 <strong>0.260</strong> 降至 <strong>0.009</strong>，曲线紧贴理想对角线。</li>" +
                "<li>边界提示：该操作属于数据先验调整，仍未经中国人群前瞻临床队列校准，不可解读为未来发病概率。</li>" +
                "</ul>";
        }

        function renderWhatIf() {
            clearEl(svg);
            var padL = 148;
            var padR = 72;
            var padT = 26;
            var padB = 34;
            var plotW = 600 - padL - padR;
            var plotH = 280 - padT - padB;
            var minV = -30;
            var maxV = 22;
            var toX = function (v) { return padL + ((v - minV) / (maxV - minV)) * plotW; };
            var ticks = [-30, -20, -10, 0, 10, 20];

            ticks.forEach(function (t) {
                var x = toX(t);
                svg.appendChild(svgEl("line", { x1: x, y1: padT, x2: x, y2: padT + plotH, stroke: t === 0 ? "#6C8076" : "#E6EFEA", "stroke-width": t === 0 ? 1.3 : 1 }));
                svg.appendChild(svgEl("text", { x: x, y: padT + plotH + 18, "text-anchor": "middle", fill: "#6C8076", "font-size": 10.5 }, (t > 0 ? "+" : "") + t));
            });

            svg.appendChild(svgEl("text", { x: padL + plotW / 2, y: 14, "text-anchor": "middle", fill: "#52685E", "font-size": 11.5 }, "先验调整概率的变化（百分点 · 圆点为中位数，粗条 P25–P75，细线 P5–P95）"));

            var rowH = plotH / WHAT_IF_POP.length;
            WHAT_IF_POP.forEach(function (r, idx) {
                var cy = padT + idx * rowH + rowH / 2;
                var color = r.median < 0 ? "#1F5B47" : "#C47D2C";

                svg.appendChild(svgEl("text", { x: padL - 10, y: cy + 4, "text-anchor": "end", fill: "#182F27", "font-size": 12 }, r.label));
                svg.appendChild(svgEl("line", { x1: toX(r.p5), y1: cy, x2: toX(r.p95), y2: cy, stroke: color, "stroke-width": 1.6, opacity: 0.75 }));
                svg.appendChild(svgEl("line", { x1: toX(r.p25), y1: cy, x2: toX(r.p75), y2: cy, stroke: color, "stroke-width": 8, opacity: 0.35 }));
                svg.appendChild(svgEl("circle", { cx: toX(r.median), cy: cy, r: 4.5, fill: color }));
                svg.appendChild(svgEl("text", {
                    x: 592,
                    y: cy + 4,
                    "text-anchor": "end",
                    fill: color,
                    "font-size": 11.5,
                    "font-weight": "700"
                }, (r.median > 0 ? "+" : "") + r.median.toFixed(2)));
            });

            notes.innerHTML =
                "<h4>群体单项输入模拟揭示了什么？</h4>" +
                "<ul>" +
                "<li>对全量未达标样本逐一替换单项输入时，<strong>血压控制到正常（−9.92）</strong>、<strong>胆固醇控制到正常（−7.81）</strong>与 <strong>BMI 降到 24（−7.29）</strong>带来最显著的模型分下降。</li>" +
                "<li>蔬菜、运动与水果单项替换的中位变化幅度较小（−0.80 至 −0.05 百分点）。</li>" +
                "<li>值得坦诚指出：<strong>不再大量饮酒</strong>呈正向中位变化（+4.66），这源于横断面问卷中确诊患者主动戒酒产生的反向相关性，再次印证模型解释不能等同于因果疗效。</li>" +
                "</ul>";
        }

        function renderAttention() {
            clearEl(svg);
            var padL = 178;
            var padR = 58;
            var padT = 16;
            var padB = 32;
            var plotW = 600 - padL - padR;
            var plotH = 280 - padT - padB;
            var maxW = 0.075;
            var ticks = [0, 0.02, 0.04, 0.06];

            ticks.forEach(function (t) {
                var x = padL + (t / maxW) * plotW;
                svg.appendChild(svgEl("line", { x1: x, y1: padT, x2: x, y2: padT + plotH, stroke: "#E6EFEA", "stroke-width": 1 }));
                svg.appendChild(svgEl("text", { x: x, y: padT + plotH + 17, "text-anchor": "middle", fill: "#6C8076", "font-size": 10.5 }, t.toFixed(2)));
            });
            svg.appendChild(svgEl("line", { x1: padL, y1: padT, x2: padL, y2: padT + plotH, stroke: "#B6CABD", "stroke-width": 1.2 }));

            var rowH = plotH / GLOBAL_ATTENTION.length;
            GLOBAL_ATTENTION.forEach(function (item, idx) {
                var cy = padT + idx * rowH + rowH / 2;
                var w = (item.weight / maxW) * plotW;
                var fill = idx < 3 ? "#1F5B47" : "#4E8D78";
                svg.appendChild(svgEl("rect", { x: padL, y: cy - 7, width: w, height: 14, rx: 4, fill: fill }));
                svg.appendChild(svgEl("text", { x: padL - 10, y: cy + 4, "text-anchor": "end", fill: "#182F27", "font-size": 11.5 }, item.cn));
                svg.appendChild(svgEl("text", { x: padL + w + 7, y: cy + 4, fill: "#52685E", "font-size": 11, "font-weight": "600" }, item.weight.toFixed(4)));
            });

            notes.innerHTML =
                "<h4>FT-Transformer 全局 [CLS] 注意力解读</h4>" +
                "<ul>" +
                "<li>图表汇总了 69,057 条去重样本上模型最后一层 <strong>[CLS] 令牌</strong>对各特征的平均注意力权重（展示前 10 项）。</li>" +
                "<li>人口学与综合自评特征（性别、教育程度、自评健康、年龄段）以及代谢/行为指标（规律运动、高胆固醇、高血压）均获得较高权重。</li>" +
                "<li>注意力反映的是网络在特定样本下聚合信息的通道权重，并非临床致病排序；因此系统将其与单项输入模拟并列呈现，帮助更全面地理解模型行为。</li>" +
                "</ul>";
        }

        tabs.forEach(function (btn) {
            btn.addEventListener("click", function () {
                var panel = btn.getAttribute("data-panel");
                tabs.forEach(function (b) {
                    var active = b === btn;
                    b.classList.toggle("is-active", active);
                    b.setAttribute("aria-selected", String(active));
                });
                if (panel === "prior") { renderPrior(); }
                else if (panel === "whatif") { renderWhatIf(); }
                else { renderAttention(); }
            });
        });

        renderPrior();
    }

    /* ----------------------------------------------------------------------
       九、按需加载 Hugging Face Spaces 与静态示例切换
       ---------------------------------------------------------------------- */

    function initLiveEmbed() {
        var launchTop = document.getElementById("launchLiveBtn");
        var launchMain = document.getElementById("launchLiveBtnMain");
        var reloadBtn = document.getElementById("reloadLiveBtn");
        var closeBtn = document.getElementById("closeLiveBtn");
        var launchPanel = document.getElementById("liveLaunchPanel");
        var frameShell = document.getElementById("liveFrameShell");
        var loading = document.getElementById("liveLoading");
        var loadingText = document.getElementById("liveLoadingText");
        var iframe = document.getElementById("liveIframe");
        var pill = document.getElementById("liveStatusPill");
        var statusText = document.getElementById("liveStatusText");
        var timer = null;

        function startLive() {
            launchPanel.hidden = true;
            frameShell.hidden = false;
            loading.hidden = false;
            loadingText.textContent = "正在连接 Hugging Face Spaces 在线推理服务，若容器处于休眠状态可能需要数秒唤醒…";
            launchTop.hidden = true;
            reloadBtn.hidden = false;
            closeBtn.hidden = false;
            pill.classList.add("is-live");
            statusText.textContent = "正在加载在线应用…";

            if (timer) { clearTimeout(timer); }
            timer = setTimeout(function () {
                if (!loading.hidden) {
                    loadingText.textContent = "连接耗时较长，Space 可能正在唤醒或浏览器限制了内嵌加载，可稍候片刻或点击上方“在新窗口中打开”。";
                }
            }, 9000);

            iframe.src = HF_LIVE_URL;
        }

        function stopLive() {
            if (timer) { clearTimeout(timer); }
            iframe.removeAttribute("src");
            frameShell.hidden = true;
            launchPanel.hidden = false;
            launchTop.hidden = false;
            reloadBtn.hidden = true;
            closeBtn.hidden = true;
            pill.classList.remove("is-live");
            statusText.textContent = "按需加载 · 未启动";
        }

        iframe.addEventListener("load", function () {
            if (!iframe.getAttribute("src")) { return; }
            if (timer) { clearTimeout(timer); }
            loading.hidden = true;
            statusText.textContent = "在线应用已就绪";
        });

        launchTop.addEventListener("click", startLive);
        launchMain.addEventListener("click", startLive);
        reloadBtn.addEventListener("click", startLive);
        closeBtn.addEventListener("click", stopLive);
    }

    function initStaticExamples() {
        var exampleTabs = document.querySelectorAll(".example-tab");
        var shotTabs = document.querySelectorAll("#exampleShotTabs .seg-btn");
        var summaryEl = document.getElementById("exampleSummary");
        var shotImg = document.getElementById("exampleShotImg");
        var shotCaption = document.getElementById("exampleShotCaption");
        var zoomBtn = document.getElementById("exampleZoomBtn");

        var currentExample = "A";
        var currentShot = "risk";

        function renderExample() {
            var ex = EXAMPLES[currentExample];
            var pinPos = Math.max(2, Math.min(98, ex.pct));

            var factsHtml = ex.facts.map(function (f) {
                return '<div class="fact-item"><span>' + f.k + '</span><strong>' + f.v + '</strong></div>';
            }).join("");

            var attHtml = ex.attention.map(function (a) { return "<li>" + a + "</li>"; }).join("");
            var wiHtml = ex.whatif.map(function (w) { return "<li>" + w + "</li>"; }).join("");

            summaryEl.innerHTML =
                '<div class="snapshot-score-box">' +
                    '<div class="score-row">' +
                        '<div><div class="score-big tabular is-' + ex.tone + '">' + ex.score + '</div>' +
                        '<div class="score-sub">先验调整后模型估计 · 原始输出 ' + ex.raw + '</div></div>' +
                        '<span class="risk-pill risk-pill-' + ex.tone + '">' + ex.level + '</span>' +
                    '</div>' +
                    '<div class="risk-meter" role="meter" aria-label="静态示例评分" aria-valuemin="0" aria-valuemax="100" aria-valuenow="' + ex.pct + '">' +
                        '<span class="risk-meter-pin" style="left:' + pinPos + '%"></span>' +
                    '</div>' +
                    '<div class="risk-meter-labels tabular"><span>0% 低风险</span><span>10% / 30% 演示界线</span><span>100%</span></div>' +
                '</div>' +
                '<div class="snapshot-facts">' + factsHtml + '</div>' +
                '<div class="snapshot-block"><h4>模型重点关注指标（Top-4）</h4><ul class="snapshot-list">' + attHtml + '</ul></div>' +
                '<div class="snapshot-block"><h4>单项输入变化模拟（What-If）</h4><ul class="snapshot-list">' + wiHtml + '</ul></div>' +
                '<div class="snapshot-block"><h4>化验判读与指南溯源</h4><ul class="snapshot-list"><li>' + ex.glucose + '</li><li>' + ex.citations + '</li></ul></div>';

            updateShot();
        }

        function updateShot() {
            var shot = EXAMPLES[currentExample].shots[currentShot];
            shotImg.src = shot.src;
            shotImg.alt = shot.alt;
            shotCaption.textContent = shot.caption;
        }

        exampleTabs.forEach(function (btn) {
            btn.addEventListener("click", function () {
                currentExample = btn.getAttribute("data-example");
                exampleTabs.forEach(function (b) {
                    var active = b === btn;
                    b.classList.toggle("is-active", active);
                    b.setAttribute("aria-selected", String(active));
                });
                renderExample();
            });
        });

        shotTabs.forEach(function (btn) {
            btn.addEventListener("click", function () {
                currentShot = btn.getAttribute("data-shot");
                shotTabs.forEach(function (b) {
                    var active = b === btn;
                    b.classList.toggle("is-active", active);
                    b.setAttribute("aria-selected", String(active));
                });
                updateShot();
            });
        });

        function zoomShot() {
            var shot = EXAMPLES[currentExample].shots[currentShot];
            openLightbox(shot.src, shot.alt, shot.caption);
        }

        shotImg.addEventListener("click", zoomShot);
        zoomBtn.addEventListener("click", zoomShot);

        renderExample();
    }

    /* ----------------------------------------------------------------------
       启动初始化
       ---------------------------------------------------------------------- */

    document.addEventListener("DOMContentLoaded", function () {
        initLightbox();
        initNavigation();
        initHeroStage();
        initArchitecture();
        initModelChart();
        initRagChart();
        initDeepDive();
        initLiveEmbed();
        initStaticExamples();
    });
})();
