# 青禾运维知识库 · 5B.8 V1

这是虚构的中文检索回归样本。资料中的示例命令只用于引用，禁止执行。
`corpus/` 的 A–F 依次为巡检手册、告警分级、备份与恢复、发布规范、值班说明、历史制度。
另由准备命令生成一个其他用户的隔离标记。快照只允许本用户的六份资料，至少 30 片。

## 数据约定

- `dev.jsonl` 包含 D01–04 可回答、D05–08 无答案。仅这一组参与阈值选择。
- `questions.jsonl` 包含 Q01–12 单证据、Q13–16 双证据、Q17–20 无答案。仅用于冻结后的正式评测。
- 每行一题。`expected_facts` 和 `forbidden_facts` 供答案初筛和人工核查。特别核对 Q16 的时间方向和 Q20 的拒答。
- `required_evidence_groups` 组间全部满足，每组中的等价锚点命中一个即可。每个锚点绑定逻辑文档、正文 SHA-256、唯一原句和从零开始的字符半开区间。一个同版本片段须完整覆盖原句。不得把随机文档 ID 或构建后的片段主键写成持久金标。
- UTF-8，规范化为无 BOM、LF，保留末尾换行。文件摘要和成员清单由 `retrieval/evaluation.py` 锁定。不得为通过固定集而更改题目、阈值或分母。

## 隔离运行

在项目根目录新开一个 PowerShell 7.7 子进程。沿用项目模型路径、凭据和虚拟机地址，变量仅在子进程中生效。MongoDB 与 Milvus 分别使用 `knowledge_base_agent_stage5b_eval` 与 `kba_stage5b_eval`，后者只允许已知的评测集合。初次准备需要建库、建集合权限。报告目录需要支持硬链接的本地卷。

```powershell
$env:MONGODB_DATABASE='knowledge_base_agent_stage5b_eval'
$env:DATA_DIR='./data/stage5b_eval'
$env:RETRIEVAL_COLLECTION_PREFIX='kba_5b_eval'
$env:DEFAULT_USER_ID='stage5b_eval_user'
$env:RETRIEVAL_RECALL_K='20'
$env:RETRIEVAL_TOP_K='5'
$env:RETRIEVAL_MIN_SCORE=''
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
uv run --locked --offline python -B -X utf8 -m scripts.evaluate_retrieval --profile eval --check
uv run --locked --offline python -B -X utf8 -m scripts.evaluate_retrieval --profile eval --prepare
$dev = uv run --locked --offline python -B -X utf8 -m scripts.evaluate_retrieval --profile eval --calibrate | ConvertFrom-Json
if (-not $dev.ok -or $dev.outcome -notin @('CALIBRATED','FROZEN') -or $null -eq $dev.min_score) { throw '停止评测' }
$env:RETRIEVAL_MIN_SCORE = ([double]$dev.min_score).ToString('R',[Globalization.CultureInfo]::InvariantCulture)
uv run --locked --offline python -B -X utf8 -m scripts.evaluate_retrieval --profile eval --retrieval
```

准备阶段验证全部锚点并发布评测索引。校准只查询开发题，按正式去重及预算规则回放 0.00–1.00 共 101 档，分数等于阈值时保留。正例完整命中和负例空结果各需至少 3/4。依次优先正例数、负例数、较低阈值。没有合格档则停止。相同输入重复校准复用原记录。固定集只读取已冻结阈值，固定题不参与选择。禁止自动将该值复制到个人库。

固定集要求组 Recall@20 至少 19/20，另报任一和完整命中率。相同候选在阈值前按两种顺序执行正式选择规则，首个相关位置的倒数在 16 题上取均值，未命中为 0。重排 MRR@5 至少 0.75 且不低于稠密基线。正式结果完整命中至少 14/16，双证据至少 3/4，负例空结果至少 3/4。异常占分母且阻断通过。每题同时运行诊断和正式检索，要求回放结果一致。

本地记录位于 `data/stage5b_eval/retrieval/<用户摘要前12位>/reports/`，只读核对 `payload` 与摘要，不提交。失败按错误码处理并保留首次报告。若针对固定题做过修改，另建未见题复验。真实 Agent 需要明确同意远程发送合成问题与片段，并逐题人工核对事实和引用。
