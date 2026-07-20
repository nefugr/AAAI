# RIDR Detection Benchmark — 完整实验报告

> 机器生成文本检测 benchmark 的全部设置、方法、结果汇总。
> 覆盖:数据构造 / 数据生成 / 数据清洗 / 52 任务 5 场景 / 8 方法接入与参数 / 统一度量协议 /
> 主实验 / 攻击鲁棒性 / 5 个辅助实验(文本长度、跨语言、改写器-代理器消融、改写温度-采样消融、模块消融)。
> 全部产物自包含于 `detection_benchmark/`(数据、冻结改写、结构缓存、六方法代码)。

---

## 目录

1. [数据构造与生成](#1-数据构造与生成)
2. [任务与场景(52 格 × 5 场景)](#2-任务与场景)
3. [统一度量协议](#3-统一度量协议)
4. [方法接入与参数配置(8 方法)](#4-方法接入与参数配置)
5. [主实验结果](#5-主实验结果)
6. [攻击鲁棒性(对抗训练默认协议)](#6-攻击鲁棒性)
7. [辅助实验](#7-辅助实验)
8. [复现说明](#8-复现说明)

---

## 1. 数据构造与生成

### 1.1 构造配方(核心)

benchmark 的每条样本是一个 **pair**:`{original = 人写文本, rewritten = AI 文本}`(human → label 0, AI → label 1)。
AI 文本不是复用外部数据集,而是**用本 benchmark 的协议现生成**,以保证人/AI 同域、同长度、可控:

1. 取真实**人写文本**(来自 DetectRL)作为 `original`;
2. 从人写文本**派生同域 prompt**(`prompt_text`):
   - `arxiv` = 论文标题;`xsum` = 新闻标题;`writing` = 写作提示;`yelp_review` = 首句;
3. 用生成器按该 prompt **写一段同域、长度匹配**的文本作为 `rewritten`(AI 侧);
4. 组成 pair,带完整元数据。

pair 字段:`pair_id, domain, model_alias, source_id, prompt_text, original, rewritten, metadata`。
`metadata` 记录 `provider, model, created_at, word_count, sentence_count`。

### 1.2 数据生成

- **生成通道**:yunwu API(`provider=yunwuapi`)。
- **4 个生成器**(`model_alias` → 实际模型):

  | model_alias | 实际生成器 |
  |---|---|
  | `gpt` | **gpt-5** |
  | `gemini` | **gemini-3** |
  | `deepseek` | **deepseek-v3** |
  | `qwen` | **qwen3-max** |

- **4 个领域**:`arxiv`(科学摘要)、`xsum`(新闻)、`writing`(创意写作)、`yelp_review`(评论)。
- **16 个单源 split** = 4 域 × 4 生成器,每 split **560 train / 140 test pairs**。
  合计 8 960 train + 2 240 test pairs(人 + AI 各半)。

### 1.3 数据清洗

- **yelp_review_deepseek boilerplate**:96% 的 AI 样本含固定模板前缀(如统一开场白),会被检测器当作 shortcut。
  已去除模板,`yelp_review_deepseek` 用**清洗版**。

---

## 2. 任务与场景

52 个 composed 任务由 16 个 split 按 `tasks/<name>/manifest.json`(train/test 的 域×生成器 配方)拼接而成,
覆盖 5 种迁移场景 + 2 个 leave-one-out 家族:

| 场景类型 | 数量 | 压力测试的分布偏移 |
|---|---|---|
| `within_domain` | 4 | 同域全生成器(分布内) |
| `within_model` | 4 | 同生成器全域(分布内) |
| `cross_domain` | 12 | 域偏移(训练一个域 → 测试另一个域) |
| `cross_model` | 12 | 生成器偏移(训练一个生成器 → 测试另一个) |
| `single_source_ood` | 12 | 窄源 + 域 + 生成器三重偏移(**最难**) |
| `leave_one_domain_out` | 4 | 多源 → 留出域(并入 cross_domain) |
| `leave_one_gen_out` | 4 | 多源 → 留出生成器(并入 cross_model) |

**headline "balanced" 指标** = 对 5 种场景类型各取均值、再对 5 类取宏平均(leave-one-out 并入 cross_domain / cross_model)。

---

## 3. 统一度量协议

所有方法输出每样本 AI-似然分数(越高越像 AI),框架**用同一份 `core/metrics.py` 计算三个指标**,确保公平:

| 指标 | 含义 |
|---|---|
| **AUROC** | 排序质量(无阈值),test 上算 |
| **TPR@5%FPR** | 固定工作点(无阈值),test 上算 |
| **F1@τ** | **部署 F1** — 阈值 τ 只在 **train** 上选,再用于 test(绝不看 test) |

两种 F1 约定并列报告:
- **Protocol A(headline)**:校准型分类器(RIDR、RoBERTa)用其 train 校准工作点 `τ=0.5`;
  打分型方法用 `τ = argmax_t F1(train, score≥t)`。
- **Protocol B**:所有方法都用 `τ = argmax_t F1(train, …)`(完全统一)。

AUROC 与 TPR@5% 无阈值,不受此选择影响。**零样本方法的 F1 阈值**用 train-best-F1(不用各自论文阈值,因后者在别处校准、迁移不过来)。

> **审计追踪**:每样本分数保存在 `results/raw_scores/<method>/<task>/{train,test}_scores.jsonl`,与 composed test.jsonl 位置对齐(human, AI, human, AI…)。

---

## 4. 方法接入与参数配置

8 个方法,分为 3 类训练范式。**接入契约**(`methods/CONTRACT.md`):每个 `methods/<name>/run.py` 接受
`--task-dir --out-dir --gpu`,输出 `{train,test}_scores.jsonl`(每行 `{"score": float 越高越像AI, "label": 0|1}`)。

### 4.1 RIDR(本方法)— 训练型 · 校准型

**核心思想**:观察文本在改写扰动下的**结构响应**。冻结一个观察者 LLM,对原文和其改写各跑一遍,
提取"时间-深度"动力学场,匹配原文-改写残差,用闭式 Fisher/LDA 头判别。

完整流水线(`methods/ridr/structural_self_detector.py`):

| 模块 | 说明 | 关键参数 |
|---|---|---|
| **RewriteGenerator** | 改写生成器。faithful 风格 prompt("忠实释义,保留每个细节") + instruct chat template | `prompt_style=faithful`, `chat_template=on`, `do_sample`, `max_new_tokens=1024` |
| **DynamicsTensorExtractor** | 从观察者隐藏态提取动力学场 `[T tokens, 31 layers, 2 channels]`:ch0=`sim_depth`(跨层 cos)、ch1=`sim_time`(跨 token cos);保留原始余弦 [-1,1] 不做 z-score | `observer=Llama-3-8B-Instruct`, `map_max_tokens=512` |
| **CNNEncoderBlock** | 网格编码器(空间编码动力学场) | `encoder_type=cnn`, `d_model=96` |
| **StructuralDifferenceMatcher** | 软对齐(cross-attention,temperature=8)原文 vs 改写 + 残差场 + 标量特征(diff_norm、local_dissim) | `use_cross_attention=on`, `use_scalar_features=on` |
| **SeparablePooling** | 沿 token/layer 加权池化到定长响应向量 | `response_dim=128` |
| **SEDAHead** | 闭式 Fisher/LDA 判别头(动量估计类内/类间散度) | `seda_dim=96`, `momentum=0.95` |
| **Loss** | BCE + λ·**有界 Fisher** 项 `σ_w²/(σ_w²+Δμ²)`(有下界、随分离饱和,停止时刻不敏感) | `λ_fisher=0.1` |

**训练配置**:`train_steps=120`(固定步数,数据规模无关)、`lr=1e-4`、`wd=1e-3`、`batch=128`、
**3-seed ensemble** {42, 123, 456}(分数取 sigmoid 均值)。

**缓存机制**:改写文本冻结在 `data/rewrites/`,提取的结构张量冻结在 `data/caches/splits/<split>/{train,test}.npz`;
每个任务的缓存由 16 个 split 缓存按 manifest **在线 recompose**(仅拼接,不重新改写),避免存 37GB 逐格缓存。

### 4.2 其余 7 方法

| 方法 | 范式 | Backbone | 关键配置 |
|---|---|---|---|
| **RepreGuard** | 训练型 | Llama-3-8B-Instruct(共享观察者) | 表征方向探针,`ntrain=512`, `rep_token=0.1`, `max_length=0`(不截断), seed 2025 |
| **RoBERTa** | 训练型 · 校准型 | roberta-base | 每任务微调,5 epochs, lr=1e-6, max_length=512, val split + load-best, seed 42 |
| **L2R**(Learning to Rewrite) | 训练型 | Llama-3-8B-Instruct + LoRA(改写器) | L2R 改写器改人写多、改 AI 少 → RAIDAR 14 维特征(1-4gram 重叠 + fuzz ratio/token_set)→ MLP(10);改写器 4-bit, `max_new=512` |
| **DNA-DetectLLM** | 零样本 | falcon-7b / falcon-7b-instruct | ppl-vs-理想修复 over 熵(NeurIPS 2025) |
| **Binoculars** | 零样本 | Falcon-7B + Falcon-7B-Instruct | 困惑度/交叉熵比,`max_token=512` |
| **Fast-DetectGPT** | 零样本 | Falcon-7B + Falcon-7B-Instruct | analytic sampling discrepancy,不截断 |
| **LastDE++** | 零样本 | GPT-Neo-2.7B | upstream `fastMDE` 核,不截断 |

> 注:RIDR / RepreGuard / RoBERTa 只用**冻结通用 LLM + 任务内训练**;L2R 的改写器在**外部领域**上为检测任务调过(带外部监督先发优势)。

---

## 5. 主实验结果

8 方法 × 52 任务,三指标 × 5 场景宏平均(×100)。**粗体**=最佳,<u>下划线</u>=次佳。

### 5.1 AUROC

| Method | Within-Dom | Within-Mod | Cross-Mod | Cross-Dom | SS-OOD | **Macro** |
|---|---|---|---|---|---|---|
| **RIDR** | <u>99.8</u> | <u>99.5</u> | <u>98.8</u> | **97.0** | <u>94.3</u> | **97.9** |
| RepreGuard | 99.7 | 97.1 | 96.3 | 95.9 | 94.2 | 96.7 |
| RoBERTa | **100.0** | **99.8** | **99.7** | 95.7 | 66.5 | 92.3 |
| L2R | 98.4 | 98.4 | 97.2 | <u>96.6</u> | **96.5** | <u>97.4</u> |
| DNA-DetectLLM | 86.9 | 87.0 | 87.0 | 86.9 | 86.0 | 86.7 |
| Binoculars | 84.6 | 84.8 | 84.8 | 84.6 | 83.7 | 84.5 |
| Fast-DetectGPT | 84.8 | 84.7 | 84.7 | 84.8 | 83.7 | 84.5 |
| LastDE++ | 86.9 | 86.9 | 86.9 | 86.9 | 86.3 | 86.8 |

### 5.2 TPR@5%FPR

| Method | Within-Dom | Within-Mod | Cross-Mod | Cross-Dom | SS-OOD | **Macro** |
|---|---|---|---|---|---|---|
| **RIDR** | <u>99.3</u> | <u>97.5</u> | <u>95.0</u> | **87.4** | 78.2 | **91.5** |
| RepreGuard | 99.1 | 84.3 | 81.1 | 82.6 | <u>78.5</u> | 85.1 |
| RoBERTa | **99.8** | **99.6** | **99.4** | <u>86.0</u> | 19.7 | 80.9 |
| L2R | 93.2 | 93.0 | 88.7 | 85.8 | **85.4** | <u>89.2</u> |
| DNA-DetectLLM | 63.7 | 61.4 | 61.4 | 63.7 | 62.3 | 62.5 |
| Binoculars | 58.1 | 57.8 | 57.8 | 58.1 | 56.8 | 57.7 |
| Fast-DetectGPT | 56.1 | 55.4 | 55.4 | 56.1 | 54.9 | 55.6 |
| LastDE++ | 55.1 | 53.6 | 53.6 | 55.1 | 53.7 | 54.2 |

### 5.3 F1(Protocol A)

| Method | Within-Dom | Within-Mod | Cross-Mod | Cross-Dom | SS-OOD | **Macro** |
|---|---|---|---|---|---|---|
| **RIDR** | <u>98.2</u> | <u>96.7</u> | <u>93.4</u> | **90.7** | <u>88.2</u> | **93.4** |
| RepreGuard | 97.6 | 88.3 | 87.5 | 83.1 | 76.9 | 86.7 |
| RoBERTa | **98.5** | **98.8** | **97.2** | 83.2 | 0.0 | 75.5 |
| L2R | 94.6 | 94.0 | 90.8 | <u>88.8</u> | **88.8** | <u>91.4</u> |
| DNA-DetectLLM | 80.1 | 81.9 | 72.2 | 78.6 | 67.7 | 76.1 |
| Binoculars | 77.7 | 79.6 | 70.5 | 75.6 | 64.7 | 73.6 |
| Fast-DetectGPT | 78.0 | 79.1 | 72.4 | 75.1 | 65.4 | 74.0 |
| LastDE++ | 79.8 | 80.2 | 76.9 | 78.7 | 74.2 | 78.0 |

**要点**:
- **RIDR 三指标 Macro 全部 #1**(97.9 / 91.5 / 93.4),领先在**部署 F1** 和**跨分布**最明显——打分型方法的阈值在偏移下迁移差,RoBERTa 在 SS-OOD 直接崩(F1 0.0、AUROC 66.5)。
- RoBERTa 在分布内(within)满分,但泛化差;L2R 靠外部监督在 SS-OOD 单项最高。

> 训练/测试集:每个场景的 train/test 由 `tasks/<name>/manifest.json` 指定的 域×生成器 配方从 16 个 split 拼接。
> within_domain=同域全生成器(560×4 train / 140×4 test);within_model=同生成器全域;cross_domain/cross_model=源→目标迁移;
> single_source_ood=单一(域,生成器)源训练→其它(域,生成器)混合测试。

### 5.4 分场景细分(AUROC,按目标域 / 目标生成器)

#### within_domain — 按域

| Method | arxiv | xsum | writing | yelp_review | Avg |
|---|---|---|---|---|---|
| RIDR | 100.0 | 99.9 | 99.7 | 99.8 | 99.8 |
| RepreGuard | 99.5 | 99.6 | 99.9 | 99.8 | 99.7 |
| RoBERTa | 100.0 | 100.0 | 99.9 | 100.0 | 100.0 |
| L2R | 99.9 | 98.0 | 97.5 | 98.2 | 98.4 |
| DNA-DetectLLM | 76.0 | 88.3 | 85.4 | 97.7 | 86.9 |
| Binoculars | 77.2 | 81.4 | 83.3 | 96.5 | 84.6 |
| Fast-DetectGPT | 77.0 | 79.1 | 86.6 | 96.3 | 84.8 |
| LastDE++ | 89.1 | 80.9 | 87.1 | 90.4 | 86.9 |

#### within_model — 按生成器

| Method | gpt | gemini | deepseek | qwen | Avg |
|---|---|---|---|---|---|
| RIDR | 99.5 | 99.5 | 99.0 | 99.8 | 99.5 |
| RepreGuard | 96.7 | 97.6 | 97.0 | 97.2 | 97.1 |
| RoBERTa | 99.9 | 99.8 | 99.7 | 99.8 | 99.8 |
| L2R | 96.4 | 98.8 | 99.1 | 99.2 | 98.4 |
| DNA-DetectLLM | 67.0 | 91.1 | 97.9 | 91.8 | 87.0 |
| Binoculars | 64.1 | 88.2 | 97.3 | 89.4 | 84.8 |
| Fast-DetectGPT | 66.7 | 88.0 | 95.7 | 88.4 | 84.7 |
| LastDE++ | 76.3 | 85.3 | 93.5 | 92.4 | 86.9 |

#### cross_domain — 按目标域

| Method | →arxiv | →xsum | →writing | →yelp_review | Avg |
|---|---|---|---|---|---|
| RIDR | 98.1 | 98.2 | 92.8 | 98.8 | 97.0 |
| RepreGuard | 95.5 | 94.5 | 94.6 | 98.9 | 95.9 |
| RoBERTa | 96.9 | 94.6 | 92.5 | 98.7 | 95.7 |
| L2R | 99.7 | 96.4 | 93.0 | 97.4 | 96.6 |
| DNA-DetectLLM | 76.0 | 88.3 | 85.4 | 97.7 | 86.9 |
| Binoculars | 77.2 | 81.4 | 83.3 | 96.5 | 84.6 |
| Fast-DetectGPT | 77.0 | 79.1 | 86.6 | 96.3 | 84.8 |
| LastDE++ | 89.1 | 80.9 | 87.1 | 90.4 | 86.9 |

#### cross_model — 按目标生成器

| Method | →gpt | →gemini | →deepseek | →qwen | Avg |
|---|---|---|---|---|---|
| RIDR | 97.9 | 99.5 | 98.1 | 99.7 | 98.8 |
| RepreGuard | 93.9 | 97.4 | 96.8 | 97.2 | 96.3 |
| RoBERTa | 99.7 | 99.8 | 99.7 | 99.8 | 99.7 |
| L2R | 92.3 | 98.5 | 99.1 | 99.0 | 97.2 |
| DNA-DetectLLM | 67.0 | 91.1 | 97.9 | 91.8 | 87.0 |
| Binoculars | 64.1 | 88.2 | 97.3 | 89.4 | 84.8 |
| Fast-DetectGPT | 66.7 | 88.0 | 95.7 | 88.4 | 84.7 |
| LastDE++ | 76.3 | 85.3 | 93.5 | 92.4 | 86.9 |

#### single_source_ood — 按目标域

| Method | →arxiv | →xsum | →writing | →yelp_review | Avg |
|---|---|---|---|---|---|
| RIDR | 96.8 | 91.6 | 90.8 | 98.1 | 94.3 |
| RepreGuard | 92.9 | 91.9 | 94.1 | 97.8 | 94.2 |
| RoBERTa | 67.4 | 44.8 | 72.0 | 81.7 | 66.5 |
| L2R | 99.5 | 96.4 | 92.6 | 97.3 | 96.5 |
| DNA-DetectLLM | 71.5 | 89.0 | 85.6 | 97.9 | 86.0 |
| Binoculars | 72.8 | 81.9 | 83.2 | 96.7 | 83.7 |
| Fast-DetectGPT | 72.7 | 79.5 | 86.3 | 96.5 | 83.7 |
| LastDE++ | 87.5 | 80.9 | 86.3 | 90.5 | 86.3 |

### 5.5 逐格明细(52 任务)

Cell 缩写:WD=within_domain,WM=within_model,SS=single_source_ood,LODO/LOGO=leave-one-domain/gen-out,`→`=迁移目标。**粗体**=该格最佳。

#### 逐格 AUROC

| Cell | Type | RIDR | RepreGuard | RoBERTa | L2R | DNA | Binoc. | FastDet | LastDE++ |
|---|---|---|---|---|---|---|---|---|---|
| WD:arxiv | within-dom | 100.0 | 99.5 | **100.0** | 99.9 | 76.0 | 77.2 | 77.0 | 89.1 |
| WD:xsum | within-dom | 99.9 | 99.6 | **100.0** | 98.0 | 88.3 | 81.4 | 79.1 | 80.9 |
| WD:writing | within-dom | 99.7 | **99.9** | 99.9 | 97.5 | 85.4 | 83.3 | 86.6 | 87.1 |
| WD:yelp_review | within-dom | 99.8 | 99.8 | **100.0** | 98.2 | 97.7 | 96.5 | 96.3 | 90.4 |
| WM:gpt | within-mod | 99.5 | 96.7 | **99.9** | 96.4 | 67.0 | 64.1 | 66.7 | 76.3 |
| WM:gemini | within-mod | 99.5 | 97.6 | **99.8** | 98.8 | 91.1 | 88.2 | 88.0 | 85.3 |
| WM:deepseek | within-mod | 99.0 | 97.0 | **99.7** | 99.1 | 97.9 | 97.3 | 95.7 | 93.5 |
| WM:qwen | within-mod | 99.8 | 97.2 | **99.8** | 99.2 | 91.8 | 89.4 | 88.4 | 92.4 |
| deepseek→gpt | cross-mod | 98.2 | 93.6 | **99.7** | 93.1 | 67.0 | 64.1 | 66.7 | 76.3 |
| deepseek→gemini | cross-mod | 99.4 | 96.9 | **99.7** | 98.7 | 91.1 | 88.2 | 88.0 | 85.3 |
| deepseek→qwen | cross-mod | 99.7 | 97.0 | **99.8** | 99.0 | 91.8 | 89.4 | 88.4 | 92.4 |
| gemini→gpt | cross-mod | 97.4 | 94.1 | **99.6** | 92.2 | 67.0 | 64.1 | 66.7 | 76.3 |
| gemini→deepseek | cross-mod | 98.1 | 96.5 | **99.6** | 98.9 | 97.9 | 97.3 | 95.7 | 93.5 |
| gemini→qwen | cross-mod | 99.7 | 97.0 | **99.8** | 99.0 | 91.8 | 89.4 | 88.4 | 92.4 |
| gpt→deepseek | cross-mod | 98.1 | 97.5 | **99.7** | 99.3 | 97.9 | 97.3 | 95.7 | 93.5 |
| gpt→gemini | cross-mod | 99.6 | 98.4 | **99.7** | 98.0 | 91.1 | 88.2 | 88.0 | 85.3 |
| gpt→qwen | cross-mod | **99.7** | 97.7 | 99.7 | 98.9 | 91.8 | 89.4 | 88.4 | 92.4 |
| qwen→gpt | cross-mod | 97.9 | 94.4 | **99.4** | 91.7 | 67.0 | 64.1 | 66.7 | 76.3 |
| qwen→deepseek | cross-mod | 98.0 | 96.8 | **99.6** | 98.8 | 97.9 | 97.3 | 95.7 | 93.5 |
| qwen→gemini | cross-mod | 99.2 | 97.6 | **99.7** | 98.6 | 91.1 | 88.2 | 88.0 | 85.3 |
| LOGO:gpt | cross-mod | 98.2 | 93.6 | **100.0** | 92.0 | 67.0 | 64.1 | 66.7 | 76.3 |
| LOGO:gemini | cross-mod | 99.6 | 96.9 | **100.0** | 98.6 | 91.1 | 88.2 | 88.0 | 85.3 |
| LOGO:deepseek | cross-mod | 98.2 | 96.5 | **100.0** | 99.2 | 97.9 | 97.3 | 95.7 | 93.5 |
| LOGO:qwen | cross-mod | 99.8 | 97.0 | **100.0** | 99.1 | 91.8 | 89.4 | 88.4 | 92.4 |
| arxiv→writing | cross-dom | 91.7 | **95.4** | 89.3 | 94.5 | 85.4 | 83.3 | 86.6 | 87.1 |
| arxiv→xsum | cross-dom | 98.5 | 96.2 | **99.7** | 97.4 | 88.3 | 81.4 | 79.1 | 80.9 |
| arxiv→yelp_review | cross-dom | 98.9 | **99.0** | 98.7 | 96.6 | 97.7 | 96.5 | 96.3 | 90.4 |
| writing→arxiv | cross-dom | 97.3 | 92.6 | 92.5 | **99.8** | 76.0 | 77.2 | 77.0 | 89.1 |
| writing→xsum | cross-dom | 96.8 | 86.4 | 80.2 | **97.0** | 88.3 | 81.4 | 79.1 | 80.9 |
| writing→yelp_review | cross-dom | 98.9 | **99.9** | 98.9 | 97.2 | 97.7 | 96.5 | 96.3 | 90.4 |
| xsum→arxiv | cross-dom | 98.2 | 97.0 | 98.9 | **99.4** | 76.0 | 77.2 | 77.0 | 89.1 |
| xsum→writing | cross-dom | 88.0 | 89.8 | 82.1 | **90.6** | 85.4 | 83.3 | 86.6 | 87.1 |
| xsum→yelp_review | cross-dom | **98.2** | 97.9 | 97.2 | 98.0 | 97.7 | 96.5 | 96.3 | 90.4 |
| yelp_review→arxiv | cross-dom | 98.4 | **100.0** | 96.0 | 99.8 | 76.0 | 77.2 | 77.0 | 89.1 |
| yelp_review→writing | cross-dom | 95.5 | 98.0 | **99.4** | 93.9 | 85.4 | 83.3 | 86.6 | 87.1 |
| yelp_review→xsum | cross-dom | **99.4** | 99.4 | 98.9 | 94.4 | 88.3 | 81.4 | 79.1 | 80.9 |
| LODO:arxiv | cross-dom | 98.6 | 92.6 | **100.0** | 99.9 | 76.0 | 77.2 | 77.0 | 89.1 |
| LODO:xsum | cross-dom | 98.3 | 96.2 | **99.6** | 96.7 | 88.3 | 81.4 | 79.1 | 80.9 |
| LODO:writing | cross-dom | 96.1 | 95.4 | **99.3** | 93.0 | 85.4 | 83.3 | 86.6 | 87.1 |
| LODO:yelp_review | cross-dom | 99.3 | 98.8 | **100.0** | 97.9 | 97.7 | 96.5 | 96.3 | 90.4 |
| SS:arxiv_gpt→writing | ss-ood | 89.0 | **99.1** | 76.0 | 97.7 | 92.5 | 90.4 | 91.1 | 89.6 |
| SS:arxiv_gpt→xsum | ss-ood | 95.4 | 96.2 | 53.7 | **97.4** | 93.7 | 87.0 | 84.5 | 84.1 |
| SS:arxiv_gpt→yelp_review | ss-ood | 99.4 | **99.6** | 76.9 | 97.7 | 98.6 | 97.8 | 97.5 | 92.5 |
| SS:writing_gemini→arxiv | ss-ood | 94.2 | 85.8 | 58.9 | **99.9** | 71.9 | 72.9 | 72.6 | 89.1 |
| SS:writing_gemini→xsum | ss-ood | 79.7 | 80.0 | 42.0 | **95.6** | 88.0 | 81.8 | 79.7 | 81.4 |
| SS:writing_gemini→yelp_review | ss-ood | 96.8 | **99.2** | 84.4 | 96.6 | 97.7 | 96.6 | 96.3 | 90.2 |
| SS:xsum_qwen→arxiv | ss-ood | 97.7 | 93.0 | 82.3 | **99.3** | 74.0 | 75.3 | 75.2 | 87.4 |
| SS:xsum_qwen→writing | ss-ood | **88.4** | 86.0 | 62.9 | 87.8 | 81.9 | 79.5 | 83.6 | 84.2 |
| SS:xsum_qwen→yelp_review | ss-ood | **98.2** | 94.7 | 83.6 | 97.7 | 97.3 | 95.9 | 95.6 | 88.7 |
| SS:yelp_review_deepseek→arxiv | ss-ood | 98.7 | **99.9** | 60.9 | 99.4 | 68.5 | 70.1 | 70.3 | 86.1 |
| SS:yelp_review_deepseek→writing | ss-ood | 95.2 | **97.1** | 77.2 | 92.3 | 82.3 | 79.8 | 84.2 | 85.1 |
| SS:yelp_review_deepseek→xsum | ss-ood | **99.7** | 99.5 | 38.6 | 96.3 | 85.4 | 76.8 | 74.2 | 77.3 |

#### 逐格 F1

| Cell | Type | RIDR | RepreGuard | RoBERTa | L2R | DNA | Binoc. | FastDet | LastDE++ |
|---|---|---|---|---|---|---|---|---|---|
| WD:arxiv | within-dom | 99.5 | 96.6 | **100.0** | 98.7 | 70.4 | 71.0 | 71.2 | 80.9 |
| WD:xsum | within-dom | 98.4 | 98.0 | **99.7** | 93.6 | 80.6 | 73.7 | 72.2 | 74.4 |
| WD:writing | within-dom | 97.3 | **98.6** | 95.9 | 91.8 | 76.9 | 75.7 | 79.0 | 80.2 |
| WD:yelp_review | within-dom | 97.8 | 97.4 | **98.5** | 94.2 | 92.5 | 90.6 | 89.8 | 83.6 |
| WM:gpt | within-mod | 96.9 | 82.3 | **99.0** | 89.8 | 66.7 | 66.7 | 66.7 | 70.6 |
| WM:gemini | within-mod | 97.0 | 91.4 | **98.9** | 94.4 | 83.9 | 80.1 | 80.1 | 78.5 |
| WM:deepseek | within-mod | 95.3 | 89.5 | **98.3** | 96.1 | 92.5 | 91.1 | 89.4 | 86.3 |
| WM:qwen | within-mod | 97.5 | 90.2 | **99.0** | 95.7 | 84.5 | 80.7 | 80.1 | 85.3 |
| arxiv→writing | cross-dom | 79.1 | 86.5 | 78.3 | **88.0** | 76.7 | 75.0 | 75.8 | 79.2 |
| arxiv→xsum | cross-dom | 93.5 | 79.2 | **99.5** | 91.8 | 80.6 | 74.6 | 72.2 | 74.5 |
| arxiv→yelp_review | cross-dom | **94.2** | 93.2 | 80.1 | 88.9 | 89.1 | 85.9 | 82.4 | 82.0 |
| writing→arxiv | cross-dom | 91.1 | 79.5 | 75.1 | **97.4** | 68.9 | 69.8 | 62.5 | 78.8 |
| writing→xsum | cross-dom | 89.5 | 76.2 | 69.2 | **90.2** | 79.7 | 73.7 | 68.8 | 74.0 |
| writing→yelp_review | cross-dom | **95.0** | 82.6 | 93.4 | 89.5 | 91.9 | 87.2 | 89.9 | 83.7 |
| xsum→arxiv | cross-dom | 87.5 | 90.1 | 87.4 | **97.1** | 70.2 | 69.8 | 70.3 | 81.1 |
| xsum→writing | cross-dom | 81.2 | 82.0 | 71.9 | **83.2** | 76.7 | 75.7 | 77.6 | 78.6 |
| xsum→yelp_review | cross-dom | 89.8 | **91.7** | 74.3 | 84.3 | 88.7 | 87.2 | 86.4 | 81.3 |
| yelp_review→arxiv | cross-dom | **93.5** | 77.1 | 54.8 | 92.6 | 65.8 | 62.5 | 63.2 | 78.7 |
| yelp_review→writing | cross-dom | 88.6 | 85.6 | **95.6** | 82.8 | 75.8 | 73.3 | 79.1 | 79.8 |
| yelp_review→xsum | cross-dom | **96.5** | 68.4 | 96.0 | 77.9 | 78.4 | 70.9 | 70.3 | 73.1 |
| SS:arxiv_gpt→writing | ss-ood | 81.3 | 82.7 | 0.0 | **93.2** | 66.7 | 66.7 | 66.7 | 69.3 |
| SS:arxiv_gpt→xsum | ss-ood | 87.7 | 88.4 | 0.0 | **89.9** | 66.7 | 66.7 | 66.7 | 68.6 |
| SS:arxiv_gpt→yelp_review | ss-ood | **96.5** | 78.4 | 0.0 | 91.9 | 66.7 | 66.7 | 66.7 | 69.8 |
| SS:writing_gemini→arxiv | ss-ood | 84.0 | 76.9 | 0.0 | **98.4** | 64.3 | 65.8 | 66.3 | 79.8 |
| SS:writing_gemini→xsum | ss-ood | 73.2 | 61.3 | 0.0 | **86.8** | 80.6 | 72.7 | 71.9 | 72.6 |
| SS:writing_gemini→yelp_review | ss-ood | 90.7 | 54.7 | 0.0 | 89.2 | **91.2** | 83.0 | 81.2 | 78.7 |
| SS:xsum_qwen→arxiv | ss-ood | 93.8 | 84.3 | 0.0 | **96.2** | 68.6 | 69.1 | 69.1 | 79.0 |
| SS:xsum_qwen→writing | ss-ood | **80.5** | 79.0 | 0.0 | 77.3 | 74.7 | 72.2 | 75.5 | 76.2 |
| SS:xsum_qwen→yelp_review | ss-ood | **93.7** | 86.8 | 0.0 | 79.8 | 88.5 | 86.6 | 86.4 | 80.8 |
| SS:yelp_review_deepseek→arxiv | ss-ood | 93.5 | 76.9 | 0.0 | **94.4** | 33.5 | 26.9 | 23.8 | 70.5 |
| SS:yelp_review_deepseek→writing | ss-ood | **86.8** | 84.6 | 0.0 | 84.3 | 64.0 | 57.2 | 69.5 | 76.9 |
| SS:yelp_review_deepseek→xsum | ss-ood | **96.2** | 68.6 | 0.0 | 84.7 | 47.0 | 42.9 | 40.6 | 67.7 |

> 完整 52 格(含全部 cross_model / leave-one-out / F1)见 `results/tables/DETAILED_TABLE.md` 与 `per_cell_metrics.csv`;此处逐格 F1 略去 cross_model 与 leave-one-out 以控制篇幅。

---

## 6. 攻击鲁棒性

### 6.1 对抗训练默认协议

- **训练**:clean + **10% character 扰动**增强(仅 AI 侧扰动,人侧不变);
- **测试**:被攻击的 test(仅 AI 侧扰动,人侧不变);
- 只有 `character` 一种攻击在训练时见过,**其余 8 种全部是未见攻击**(泛化测试);
- 零样本方法无训练阶段。

### 6.2 9 攻击 AUROC(×100)

| Method | Clean | Para. | Polish | Char. | Word | BackTr. | DataMix | Pmt-FS | Pmt-ICO | DIPPER |
|---|---|---|---|---|---|---|---|---|---|---|
| **RIDR** | <u>99.8</u> | <u>99.9</u> | <u>99.9</u> | <u>98.8</u> | 96.1 | <u>99.7</u> | 85.9 | <u>99.8</u> | <u>99.9</u> | <u>99.3</u> |
| RepreGuard | 99.7 | 99.8 | 99.8 | 96.4 | <u>98.3</u> | 99.7 | 95.5 | 95.5 | 97.0 | 98.7 |
| RoBERTa | **100.0** | **100.0** | **100.0** | **99.9** | **100.0** | **100.0** | **96.6** | **100.0** | **100.0** | **100.0** |
| L2R | 98.4 | 94.2 | 99.0 | 96.9 | 95.9 | 98.5 | <u>96.0</u> | 98.5 | 98.3 | 96.8 |
| DNA-DetectLLM | 86.9 | 75.5 | 86.3 | 58.5 | 61.4 | 86.1 | 72.5 | 94.8 | 94.7 | 89.6 |
| Binoculars | 84.6 | 68.2 | 82.5 | 44.2 | 44.0 | 82.3 | 68.7 | 93.4 | 92.9 | 88.9 |
| Fast-DetectGPT | 84.8 | 68.9 | 82.4 | 46.8 | 45.7 | 82.1 | 77.5 | 91.2 | 90.8 | 88.4 |
| LastDE++ | 86.9 | 65.7 | 81.4 | 26.7 | 12.0 | 79.1 | 51.4 | 91.2 | 90.3 | 88.5 |

**攻击类型**:paraphrase(释义)、polish(润色)、character(字符扰动)、word(词替换)、back_translation(回译)、
data_mixing(混入人写句)、prompt_few_shot / prompt_ICO(提示攻击)、dipper(DIPPER 释义模型)。

**要点**:
- 加对抗训练后 RIDR 对表面扰动(character 98.8、word 96.1)稳健,且**语义攻击(释义/润色/回译/提示/DIPPER)几乎不掉**(≥99.3)。
- 零样本方法对 character/word 崩溃(LastDE++ 12.0、Binoculars 44.0);RoBERTa 对抗训练后近乎满分但泛化以过拟合换取;
  data_mixing 是所有方法的共同短板(RIDR 85.9)。

---

## 7. 辅助实验

均为**子采样 + 典型方法**的针对性实验,脚本在 `analysis/`,表在 `results/tables/EXP_*.md`。

### 7.1 文本长度鲁棒性(`EXP_length.md`)

- **训练集**:每个 within 域的 within_domain **train**(560 pairs / 域,4 生成器混合);
- **测试集**:该域的 within_domain **test**(140 pairs / 域),按每样本词数分箱;
- 复用主实验分数(RIDR=3-seed ensemble),每域指标再对 4 域平均(原始分数不跨域校准);F1 用该域 train-best-F1 阈值。

**AUROC**

| Method | <150 | 150-225 | 225-325 | >325 | overall |
|---|---|---|---|---|---|
| **RIDR** | **99.9** | **99.9** | 99.8 | 99.9 | **99.8** |
| RepreGuard | 97.9 | 99.7 | **100.0** | **100.0** | 99.7 |
| L2R | 95.3 | 98.6 | 98.9 | 98.4 | 98.4 |
| Fast-DetectGPT | 84.7 | 82.2 | 85.6 | 88.9 | 84.8 |

**TPR@5%FPR**

| Method | <150 | 150-225 | 225-325 | >325 | overall |
|---|---|---|---|---|---|
| **RIDR** | **99.0** | **99.4** | 99.0 | 99.6 | **99.3** |
| RepreGuard | 95.2 | 99.3 | **100.0** | **100.0** | 99.1 |
| L2R | 66.8 | 94.2 | 95.7 | 94.1 | 93.2 |
| Fast-DetectGPT | 57.3 | 51.7 | 59.2 | 69.0 | 56.1 |

**F1(域 train 阈值)**

| Method | <150 | 150-225 | 225-325 | >325 | overall |
|---|---|---|---|---|---|
| **RIDR** | **99.0** | **98.0** | **98.2** | 99.1 | **98.2** |
| RepreGuard | 90.2 | 97.3 | 97.9 | **99.2** | 97.6 |
| L2R | 92.0 | 92.8 | 94.9 | 94.2 | 94.6 |
| Fast-DetectGPT | 76.1 | 75.8 | 76.5 | 86.7 | 78.0 |
| _样本数_ | 602 | 1761 | 1549 | 568 | 4480 |

**结论**:RIDR 各长度段、各指标最稳,**短文本(<150 词)也不掉**(AUROC 99.9 / TPR 99.0);
RepreGuard 短文本 TPR 掉到 95.2、F1 掉到 90.2;L2R 短文本 TPR 骤降到 66.8,零样本 Fast-DetectGPT 全段最弱。

### 7.2 跨语言:中文训练 → 英文测试(`EXP_crosslingual.md`)

- **语料构造**(`analysis/build_chinese_data.py`,按 benchmark 配方):中文人写百科(DetectRL baike)作 original,
  首句作 prompt,yunwu `gpt-4o-mini` 仿写中文正文作 rewritten;**600 对全做训练**。
- **英文测试**:4 个 within 域各抽 100 对。语料**全部集中在** `analysis/crosslingual/`(`zh_train.jsonl` + `en_test_<域>.jsonl`)。
- **F1 阈值只在中文 train 上选** → 测中文校准点能否迁移到英文。

| Method | AUROC-arxiv | AUROC-xsum | AUROC-writing | AUROC-yelp | **AUROC** | TPR@5% | F1 |
|---|---|---|---|---|---|---|---|
| **RIDR** | 93.4 | 92.5 | 99.1 | 98.1 | **95.8** | **83.2** | **86.7** |
| RepreGuard | 79.0 | 85.7 | 94.4 | 94.7 | 88.4 | 59.7 | 76.6 |
| RoBERTa | 29.0 | 13.3 | 63.4 | 45.3 | 37.7 | 5.8 | 0.0 |
| L2R | 50.7 | 76.3 | 76.8 | 86.9 | 72.7 | 13.8 | 76.7 |
| Fast-DetectGPT(零样本) | 71.5 | 83.5 | 84.1 | 97.2 | 84.1 | 58.2 | 75.9 |

**结论**:RIDR **只用中文训练即可检测英文 AI 文本,AUROC 95.8 稳居 #1**(比同语言英文仅低约 2 点),说明其改写诱导的结构信号**语言无关**。
RoBERTa 崩到 37.7(纯监督分类器学到中文表面特征在英文上系统性反向);L2R 崩到 72.7(英文调的改写器 + 编辑距离特征不跨语言迁移,改写覆盖已验证 100%,非 bug)。

### 7.3 改写器 / 代理器模型消融(`EXP_ablation_models.md`)

- **训练/测试集**:arxiv 域子采样,**250 train / 200 test pairs**(域内),每配置在此重跑完整 RIDR 流水线(新建缓存);
- 变量:换改写器或观察者模型,其余固定。

| Config | Rewriter | Observer | AUROC |
|---|---|---|---|
| baseline | Llama-3-8B-Instruct | Llama-3-8B-Instruct | 99.8 |
| rewriter=Llama3.1 | Llama-3.1-8B-Instruct | Llama-3-8B-Instruct | 100.0 |
| rewriter=Falcon-inst | falcon-7b-instruct | Llama-3-8B-Instruct | 99.9 |
| observer=Llama3.1 | Llama-3-8B-Instruct | Llama-3.1-8B-Instruct | 99.4 |
| observer=Falcon | Llama-3-8B-Instruct | falcon-7b | 100.0 |
| observer=Qwen2.5-7B | Llama-3-8B-Instruct | Qwen2.5-7B-Instruct | 99.9 |

**结论**:AUROC 全在 99.4-100.0 → RIDR 信号对改写器/代理器选择**基本不敏感**,跨 Llama / Falcon / Qwen **三个模型家族**(不同厂商、架构、层数)均验证。

### 7.4 改写温度 / 采样策略消融(`EXP_ablation_rewrite.md`)

- **训练/测试集**:同 §7.3 的 arxiv 域子采样(**250 train / 200 test pairs**,域内);
- 变量:仅改改写采样策略(观察者=改写器=Llama-3-8B-Instruct),每配置重跑完整流水线(改写文本随策略变,需重建缓存)。

| Rewrite sampling | AUROC |
|---|---|
| greedy(默认) | 99.8 |
| sample T=0.7 | 99.9 |
| sample T=1.0 | 99.3 |

**结论**:99.3-99.9,采样策略同样**几乎不影响**。与 §7.3 共同说明:RIDR 信号来自"改写→动态场"机制本身,而非某个具体模型或采样配置。

### 7.5 模块 / 架构消融(`EXP_ablation_modules.md`)

- **训练/测试集**:4 个 within_domain 任务各自的 **train(560 pairs/域)/ test(140 pairs/域)全量**,指标对 4 域平均;
- 每配置**复用主实验冻结 faithful@1024 缓存**(recompose,不重新改写),故 **Full RIDR 即主实验模型**(单 seed vs 3-seed ensemble);每行只改动一个组件。

| Component | AUROC | Δ | TPR@5%FPR | Δ |
|---|---|---|---|---|
| **Full RIDR** | 99.8 | | 99.5 | |
| w/o rewrite anchor(单流) | 99.8 | −0.0 | 99.1 | −0.4 |
| depth channel only | 99.8 | −0.0 | 99.1 | −0.4 |
| time channel only | 98.7 | −1.1 | 93.3 | **−6.2** |
| w/o soft alignment(硬对齐) | 99.6 | −0.2 | 98.5 | −0.9 |
| **w/o grid encoder** | 97.1 | **−2.7** | 87.9 | **−11.6** |

**结论**:域内可见的必要模块是**网格编码器**(TPR −11.6)和 **time 通道**(−6.2);depth 是主力通道。
改写锚(dual-stream)与软对齐的价值在域内接近饱和、体现不出——其增益在**跨域泛化与抗攻击**场景显现(如 cross_model 改写锚提升明显)。

> 单通道消融通过 `--channels {both,depth,time}` 切缓存 `[T,L,2]` 最后一维实现;其余开关(`--disable_rewrite` / `--disable_cross_attention` / `--encoder_type`)方法本已支持。

---

## 8. 复现说明

- **冻结改写**:RIDR 改写器是随机采样,故精确改写文本冻结在 `data/rewrites/`,结构张量冻结在 `data/caches/splits/`,
  指标从冻结缓存复现,不重采样。
- **确定性**:提取与打分确定;RIDR seed {42,123,456},RepreGuard seed 2025,RoBERTa seed 42。
- **运行**:`bash run_all.sh`(全量) / `bash run_method.sh <name>`(单方法) / `python core/aggregate.py`(仅重算表,无 GPU)。
  `core/run_benchmark.py` 按 GPU 显存调度、幂等(已有分数的任务跳过)。
- **辅助实验**:`python analysis/exp_<name>.py --run --gpus <...>`;消融复用冻结缓存,recompose 为秒级 numpy 拼接。
- **外部依赖**:仅模型权重(Llama-3-8B-Instruct、Falcon-7B(-Instruct)、GPT-Neo-2.7B、roberta-base、Qwen2.5-7B),从本地 HF/modelscope 缓存引用。

---

### 表格索引

| 文件 | 内容 |
|---|---|
| `MAIN_TABLE.md` | 主实验 8 方法 × 3 指标 × 5 场景 |
| `ATTACK_TABLE.md` | 攻击鲁棒性 9 攻击 |
| `DETAILED_TABLE.md` | 逐格(52 任务)明细 |
| `EXP_length.md` | 文本长度鲁棒性 |
| `EXP_crosslingual.md` | 跨语言 中训英测 |
| `EXP_ablation_models.md` | 改写器/代理器消融(含 Qwen) |
| `EXP_ablation_rewrite.md` | 改写温度/采样消融 |
| `EXP_ablation_modules.md` | 模块/架构消融 |
| `per_cell_metrics.csv` | 逐格三指标原始值 |
