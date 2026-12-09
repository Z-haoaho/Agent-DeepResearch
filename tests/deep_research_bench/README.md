# DeepResearch Bench (RACE) — LangSmith 评测

把官方 DeepResearch Bench 的 **RACE**（Reference-based Adaptive Criteria-driven Evaluation）
评测迁移到 LangSmith 上，代码风格与 `tests/default` 保持一致：

- `run_evaluate.py`：评测主入口，写法与 `tests/default/run_evaluate.py` 一致（跑 `deep_research` 智能体 + `client.aevaluate` 在 LangSmith 上评分）；
- `evaluators.py`：LangSmith 评估器，所有结构化数据（criteria 数据、评判模型输出、清洗输出）均用 **pydantic** 校验；
- `prompts_en.py` / `prompts_zh.py`：RACE 合并评分提示词与文章清洗提示词（源自官方 benchmark 的 `prompt/score_prompt_*.py`、`prompt/clean_prompt_*.py`）；
- `prepare_dataset.py`：把 benchmark 的 query + cleaned 参考文章 + 任务专属 criteria 构建成 LangSmith 数据集；
- `schemas.py`：pydantic 数据模型（`CriteriaData` 等），构建数据集与评估器共用。

数据位于本目录 `data/`（源自官方 benchmark 的 data 目录）。**参考文章与 criteria 都会随数据集
上传到 LangSmith 云端**（`reference_outputs.answer` / `reference_outputs.criteria`），评估器运行时
从云端取回并做 pydantic 校验，不再读本地 `data/`。

## 目录结构

```
tests/deep_research_bench/
├── run_evaluate.py      # 评测主入口（跑智能体 + LangSmith 评分）
├── evaluators.py        # eval_race_quality 评估器（pydantic 结构化校验，从云端取数据）
├── prompts_en.py        # 英文评分/清洗提示词
├── prompts_zh.py        # 中文评分/清洗提示词
├── prepare_dataset.py   # 构建 LangSmith 数据集（上传 query + 参考文章 + criteria）
├── schemas.py           # pydantic 数据模型（建库与评估共用）
├── data/                # 官方 benchmark 数据（建数据集时使用，评估时不读）
└── README.md
```

## 使用步骤

1. **刷新包映射**：本目录注册在 `pyproject.toml` 的 `deep_research_bench` 包中，
   修改后需要重新执行一次可编辑安装：

   ```bash
   pip install -e .
   ```

2. **配置环境变量**：`.env` 中需要 `LANGSMITH_API_KEY`、`OPENAI_API_KEY`、`TAVILY_API_KEY`、
   `DEEPSEEK_API_KEY` 等（评分模型 GPT-6.1 Terra 与清洗模型 GPT-6 Luna 走中转站 OpenAI，与官方 RACE 协议一致）。
   脚本会按自身文件位置定位仓库根目录的 `.env`（不依赖运行时目录），并覆盖进程里已存在的同名旧变量；
   如果报 `401 "Invalid token"`，说明 `LANGSMITH_API_KEY` 无效/过期，请到
   <https://smith.langchain.com/settings> 重新生成并更新 `.env`。

3. **构建数据集**（一次性）：

   ```bash
   python tests/deep_research_bench/prepare_dataset.py
   # 数据集名默认为 "Deep Research Bench (RACE)"；重建用 --force
   ```

   每行数据：`inputs.messages` 为任务 prompt；`inputs.prompt` / `inputs.topic`（领域）/ `inputs.language`（语言）
   供评估器按领域、语言分组，`reference_outputs.answer` 为 cleaned 参考文章，
   `reference_outputs.criteria` 为该任务专属评估标准（四维权重 + 各维细则，构建时已过 pydantic 校验）；
   同一套字段（`id`、`topic`、`language`）也写入 example 的 metadata，可在 LangSmith UI 中按 metadata 过滤。

   **子集**：支持 `--language {all,zh,en}` 按语言过滤、`--one-per-topic` 每个领域只保留一条（id 最小），例如：

   ```bash
   # 创建 22 条中文候选任务，每个领域一条
   python tests/deep_research_bench/prepare_dataset.py \
       --dataset-name "Deep Research Bench (RACE) ZH subset" \
       --language zh --one-per-topic
   ```

   注意：子集务必用独立的 `--dataset-name`（避免覆盖完整数据集），并把 `run_evaluate.py` 里的
   `dataset_name` 改成同一个名字再跑评测。

4. **运行评测**：复用已上传的 `Deep Research Bench (RACE) ZH subset`，只评估固定的 5 条中文任务：
   `1`（金融与商业）、`8`（科学与技术）、`21`（教育与就业）、`31`（历史）、`47`（旅行）。
   按 example metadata 中的 benchmark 任务 ID 选取；如果缺少样本或不符合要求，会在启动评测前报错。
   已有该数据集时，不需要重建或上传。

   ```bash
   python tests/deep_research_bench/run_evaluate.py
   ```

## 评估指标（每行返回 5 个分数，0-1，越大越好）

官方 RACE 算法：评判模型按任务专属标准逐条给目标文章（article_1）与参考文章（article_2）
打 0-10 分，按维度权重加权后归一化为 `target / (target + reference)`：

| key                                | 含义             |
| ---------------------------------- | ---------------- |
| `race_overall_score`               | 总分归一化       |
| `race_comprehensiveness_score`     | 全面性维度       |
| `race_insight_score`               | 洞察力维度       |
| `race_instruction_following_score` | 指令遵循能力维度 |
| `race_readability_score`           | 可读性维度       |

`score > 0.5` 表示目标文章在该维度上优于参考文章。

## 与官方 benchmark 的对应关系

| 官方 benchmark                                         | 本目录                                                           |
| ------------------------------------------------------ | ---------------------------------------------------------------- |
| `deepresearch_bench_race.py` 评分流程                  | `run_evaluate.py` + `evaluators.py`                              |
| `prompt/score_prompt_en.py` / `score_prompt_zh.py`     | `prompts_en.py` / `prompts_zh.py`                                |
| `utils/score_calculator.py` 加权算法                   | `evaluators.py` 中的 `calculate_weighted_scores`                 |
| `utils/clean_article.py` 文章清洗                      | `evaluators.py` 中的 `_clean_article`                            |
| `data/criteria_data/criteria.jsonl`                    | 上传到数据集 `reference_outputs.criteria`（云端，pydantic 校验） |
| 参考文章 `data/test_data/cleaned_data/reference.jsonl` | 数据集 `reference_outputs.answer`                                |

说明：

- 评估对象由"预先保存的目标文章文件"改为**实时跑 `deep_research` 智能体**生成（LangSmith 的 `target`）；
- 参考文章与 criteria 均走云端：`prepare_dataset.py` 上传，`evaluators.py` 从 `reference_outputs` 取回并校验；
  改过数据集结构的旧数据集需 `prepare_dataset.py --force` 重建（旧数据行没有 `criteria` 字段，评估器会报错提示）；
- 目标文章的清洗遵循官方协议（去除引用标记与参考文献），超长文章（>30 万字符）跳过清洗、清洗失败回退原文；
- 官方 benchmark 的 **FACT**（引用真实性）管线暂未迁移，可在此框架上按同样风格补充。
