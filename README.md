# Who & When Benchmark 复现（Agent Failure Attribution）

本仓库用于复现论文 **Which Agent Causes Task Failures and When? On Automated Failure Attribution of LLM Multi-Agent Systems** 的 *Who & When benchmark* 实验流程，基于原始代码仓库：

- 原始实现（官方）：https://github.com/ag2ai/Agents_Failure_Attribution

本项目聚焦两件事：

1. **Inference（归因推理）**：对 multi-agent trace 进行 “谁导致失败（who）& 何时发生（when）” 的推理，产出结构化预测结果。
2. **Evaluation（评估）**：将预测的 who/when 与数据集中提供的 ground truth 对齐，计算准确率，并输出 summary。

---

## 目录结构

```
.
├── inference.py                 # 运行归因推理：all_at_once / step_by_step / binary_search
├── evalute.py                   # 评估推理结果（含 random baseline）
├── utils.py                     # JSON/JSONL 读写与格式转换工具
├── dataset/
│   ├── who&when_benchmark.jsonl # 合并后的 benchmark（推荐直接使用）
│   └── who&when_benchmark_2_json.json
└── result/
    ├── inference_results_x_*_x_*.jsonl
    ├── inference_results_x_*_x_*_2_json.json
    ├── summary_result.jsonl
    └── summary_result_2_json.json
```

---

## 数据集说明（dataset）

原始 Who&When benchmark 数据集分为两类：

- `Algorithm-Generated`：自动化算法生成的 multi-agent 运行 trace（126 条）
- `Hand-Crafted`：人工构造的 trace（58 条）

本仓库将两部分数据 **合并成一个 JSONL 文件**：`dataset/who&when_benchmark.jsonl`，便于统一导入和推理。

### ID 处理

由于两类数据的 `question id` 可能重叠，本项目对样本重新分配了 `question_ID`（使用 UUID 思路），保证全局唯一；评估时通过字段 `label` 区分数据来源即可。

### 样本字段（核心）

`dataset/who&when_benchmark.jsonl` 每行是一个样本，常见字段包括：

- `question_ID`：样本唯一 ID
- `label`：`Algorithm-Generated` / `Hand-Crafted`
- `question`：任务问题
- `ground_truth`：参考答案（当前推理 prompt 中会显式提供）
- `history`：multi-agent 对话/执行轨迹（列表）
- `mistake_agent`：标注的出错 agent（ground truth）
- `mistake_step`：标注的首次出错 step（ground truth）
- `mistake_reason`：标注原因（ground truth）

> 注意：`history` 中 agent 字段在两类数据上不完全一致：  
> - `Algorithm-Generated` 使用 `name`  
> - `Hand-Crafted` 使用 `role`  
> 推理脚本中已按 `label` 自动选择索引字段。

---

## 归因推理（inference）

脚本：`inference.py`

实现了三种归因策略（与结果文件名对应）：

- `all_at_once`：一次性输入完整对话，让模型直接输出 who/when/reason
- `step_by_step`：逐步检查每个 step 是否出现关键错误，首次判定为错的 step 即为 when
- `binary_search`：让模型对对话片段做“上半/下半”判断，递归定位最关键错误 step（LLM-guided 二分）

### 运行方式

1) 配置 API（建议使用环境变量，避免把 key 写进代码）
- `--api_key`
- `--base_url`
- `--model`

2) 运行推理（示例）：

```bash
python inference.py \
  --attribute_method all_at_once \
  --model deepseek-v3.2 \
  --api_key YOUR_API_KEY \
  --base_url YOUR_BASE_URL
```

输出文件（自动追加写入，支持断点续跑）：

- `result/inference_results_x_{attribute_method}_x_{model}.jsonl`
- 同时会自动生成对应的 `_2_json.json` 便于查看

### 推理结果格式（每条）

推理脚本会将模型返回字段规范化为：

- `predicted_agent`
- `predicted_step`
- `reason_for_mistake`

并保留 ground truth：

- `mistake_agent`
- `mistake_step`
- `mistake_reason`

---

## 评估（evaluation）

脚本：`evalute.py`（文件名沿用当前仓库拼写）

评估逻辑：

- 分 `Algorithm-Generated` 与 `Hand-Crafted` 两部分分别计算：
  - Agent level accuracy：`predicted_agent == mistake_agent`
  - Step level accuracy：`predicted_step == mistake_step`
- 同时计算并写入 `random` baseline（对每条样本按 `1/agent_num`、`1/step_num` 累计期望正确率）

### 运行方式

```bash
python evalute.py \
  --attribute_method all_at_once \
  --model deepseek-v3.2
```

输出：

- 控制台打印汇总结果
- `result/summary_result.jsonl`（以及 `_2_json.json`）

---

## 结果文件（result）

- `inference_results_x_*.jsonl`：逐样本预测结果（用于评估与分析）
- `summary_result.jsonl`：按方法/模型聚合后的准确率汇总（含 random baseline）

---

## 复现建议

- 为了可复现性，建议记录并固定：
  - `model`、`base_url`、`temperature`（本项目固定为 0）
  - `max_tokens`、并发数 `max_concurrent`
- 由于推理过程依赖外部 LLM 服务，评估结果可能随模型版本/服务差异而波动。

---

## 实验结果（本仓库跑出的 deepseek-v3.2）

评估脚本会把结果写入 `result/summary_result.jsonl`（同时生成 `result/summary_result_2_json.json` 便于阅读）。下面表格把本仓库当前已有的 `deepseek-v3.2` 结果整理成论文同款的 two-level 指标展示（数值为准确率，单位 %）。

| Method | DeepSeek-V3.2 |  |  |  | GPT-4o |  |  |  |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|  | Algo Agent | Algo Step | Hand Agent | Hand Step | Algo Agent | Algo Step | Hand Agent | Hand Step |
| Random | 29.10 | 12.00 | 19.06 | 4.16 | 29.10 | 19.06 | 12.00 | 4.16 |
| All-at-Once | 59.52 | 22.22 | 67.24 | 3.45 | 54.33 | 12.50 | 55.17 | 5.26 |
| Step-by-Step | 47.62 | 31.75 | 48.28 | 22.41 | 35.20 | 25.51 | 34.48 | 7.02 |
| Binary Search | 46.03 | 26.19 | 24.14 | 10.34 | 44.13 | 23.98 | 51.72 | 6.90 |

> 说明：
> - Random 为随机 baseline（对每条样本按 `1/agent_num`、`1/step_num` 的期望正确率累加得到）。
> - deepseek结果来自当前仓库 `result/summary_result_2_json.json` 中 `Model=deepseek-v3.2` 的汇总。
> - gpt-4o结果来自原始论文结果进行对比
---

## 对齐论文/原仓库（gpt-4o）结果

你提供的截图是原本使用 `gpt-4o` 复现得到的表格结果（用于对照）。为避免手工抄写错误，建议将该表格数值以文本/JSON 的形式补充到 README（或直接放一张 `docs/gpt4o_result.png` 并在此处引用）。

---

## 致谢 / 引用

- 官方代码与数据处理基于： https://github.com/ag2ai/Agents_Failure_Attribution
- 论文：Which Agent Causes Task Failures and When? On Automated Failure Attribution of LLM Multi-Agent Systems
