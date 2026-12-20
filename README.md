# 语策 / FinSight

自然语言选股 Agent。用户说人话 → 解析为结构化策略 JSON → 在候选池上筛选 → 给出逐条理由与风险提示 → 多轮修订。

FinSight（语策）是一个面向 A 股的中文自然语言选股条件搜索引擎：支持行业/指标/风险等条件的自然语言解析、规则 + LLM 混合语义解析、主动澄清、多轮修订、偏好记忆与双快照价量回测。本项目为 NLP 课程大作业，属于研究工具，不预测涨跌、不荐股、不构成投资建议。

> 定位：研究工具，不是投资建议；不预测涨跌，不接券商，不上实时行情。

## 当前进度

| 阶段 | 状态 | 产出 |
|---|---|---|
| 0 环境与数据 | ✅ 完成 | 独立 venv、数据快照、DeepSeek 连通性验证 |
| 1 工具层 | ✅ 完成 | schema / screen / explain / risk，含自动更新共 27 个测试通过 |
| 基础设施 | ✅ 完成 | 快照指针 + 每日自动更新部件（`数据更新机制.md`） |
| 2 规则解析 + 最小 UI | ✅ 完成 | 规则解析、策略卡、Streamlit 界面，43 个测试通过 |
| 3 LLM 解析 | ✅ 完成 | DeepSeek Prompt + Schema 校验 + 重试/规则回落，混合解析，50 个测试通过 |
| 4 澄清 + 多轮 | ✅ 完成 | Jaccard 影响度、≤2 问主动澄清、增量修订与撤销，91 个测试通过 |
| 5 记忆 + 回测 | ✅ 完成 | SQLite 轮次与偏好持久化、多会话历史对话、召回来源展示、领域词覆盖扩展、双快照价量回测，149 个测试通过 |
| 6 评测 | ✅ 完成 | 独立 test 集（36 单轮 + 18 多轮/记忆）、规则/LLM/混合 baseline、消融与错误分析，152 个测试通过 |
| 6.5 输入鲁棒性 + Agent 行为 | ✅ 完成 | 中文数字/繁体/错别字规范化、意图守卫与空查询引导、歧义槽位枚举、hybrid LLM 修订兜底，199 个测试通过 |
| 6.6 NLP 增强 | ✅ 完成 | 127 个快照行业词典（去 Ⅱ 后缀/大类映射/排除/候选建议）、保守模糊纠错、模板式 NLG 抽离与数字一致展示，234 个测试通过 |
| 7 交付 | ✅ 完成 | 最终报告、5 分钟 PPT 与讲稿、现场 Demo、提交前检查与安全打包 |

## 目录

```
agent/           核心代码
  nlu/           规则解析、LLM 解析、行业词典（industry.py）、模糊纠错（fuzzy.py）、模板 NLG（nlg.py）
  dialogue/      对话状态、澄清（clarify.py）、修订（revise.py）、记忆召回
  tools/         screen / explain / risk / backtest（双快照价量回测）
  store/         SQLite 记忆（memory.py，data/memory.sqlite）
  llm/           DeepSeek 客户端
  tests/         单元测试
data/            数据快照（当前 2026-12-14；基线 2026-10-09 保留）
  snapshots/     带日期快照 + meta + sha256
  current.json   当前快照指针
  scan_latest.parquet / scan_latest_meta.json  兼容回退副本（已同步为当前快照）
eval/            评测集（dev / test / holdout .jsonl）与评测脚本
reports/         评测结果（eval_stage3/4/5/6、eval_holdout 的 .md / .json）
scripts/         环境与连通性自检、数据更新、打包脚本
paper/           课程论文 PDF 与 5 分钟答辩 PPT
```

## 论文与答辩材料

- [课程论文 PDF：FinSight: A Hybrid Natural-Language Agent for Auditable Stock Screening](paper/FinSight-A-Hybrid-Natural-Language-Agent-for-Auditable-Stock-Screening.pdf)
- [5 分钟答辩 PPT](paper/FinSight-5分钟答辩.pptx)

## 环境准备

```bash
# Windows（Git Bash）
python -m venv .venv
./.venv/Scripts/python.exe -m pip install -r requirements-lock.txt

# macOS / Linux
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
```

激活虚拟环境后（Windows Git Bash：`source .venv/Scripts/activate`；macOS / Linux：`source .venv/bin/activate`），下面命令统一使用 `python`。也可以不激活，直接使用解释器路径（Windows：`./.venv/Scripts/python.exe`；macOS / Linux：`.venv/bin/python`）。

## 运行

```bash
# 环境与连通性自检
python scripts/check_env.py
python scripts/check_llm.py
python scripts/demo_stage1.py
python -m pytest agent/tests -q

# 数据新鲜度检查 / 手动更新
python scripts/update_data.py --check
python scripts/update_data.py

# 启动 Streamlit 界面
python -m streamlit run agent/app.py

# 阶段 3 评测：规则 / LLM / 混合
python eval/compare_parsers.py

# 阶段 4 评测：多轮澄清与修订
python eval/compare_dialogue.py

# 阶段 5 评测：记忆召回 / 偏好合并 + 价量回测演示
python eval/compare_memory.py

# 阶段 6 评测：独立 test 集 baseline / 消融 / 错误分析
python eval/eval_stage6.py

# Holdout 最终盲测（一次性，不用于调参）
python eval/eval_holdout.py
```

## 记忆与回测

- 本地记忆：轮次与偏好存在 `data/memory.sqlite`（已 gitignore，可用 `FINSIGHT_MEMORY_DB` 覆盖路径）；自动沉淀预算、风险偏好、常排除行业、持仓。
- 多会话：侧栏「新开对话」开启新会话（旧会话保留在历史中）；「历史对话（N）」可查看标题/轮数/时间并点“继续此对话”恢复上下文与结果；每个页面会话有唯一 `session_id`。
- 召回：新会话输入“还是老样子 / 按之前偏好 / 照旧”等，会合并已保存偏好并显示来源；普通查询不会静默套用。侧栏可查看并“清空记忆”。
- 价量回测（演示）：在基线 2026-10-09 快照选股、期末 2026-12-14 快照算区间收益并与全候选池等权基准对比；仅接受价量/动量类条件，财务/风险字段会被拒绝；详见 `阶段记录.md` 阶段 5 与 `reports/eval_stage5.md`。不构成投资建议。

## API Key 配置

- 启动界面后，在左侧栏「API Key 设置」里粘贴 DeepSeek key，点“保存 Key”即可（写入本地 `.env`，不随包分发）；也可手动编辑 `.env`。
- 未配置 key 时可在左侧栏选择「仅规则（离线）」；默认的混合模式在 LLM 失败时会自动回落到规则。
- 界面已支持主动澄清（显示各解释的结果只数、应用选择）和多轮修订（“太贵了”“不要银行”“只要3只”等），左侧栏可撤销上一步。
- 直接输入行业名即可筛选：如“银行”“汽车”“医药”“电力设备”“食品饮料”，默认按综合得分展示前 10 只；支持常见大类映射和“不要 XX / 除了 XX”排除，输入近似错别字（如“光伏设各”）会给出纠正/候选提示。

Agent 启动时调用 `agent.auto_update.ensure_fresh_data()` 即可自动检查并在后台更新，详见 [`数据更新机制.md`](数据更新机制.md)。

阶段任务与完成记录见 [`阶段记录.md`](阶段记录.md)；风险规则与判定标准见 [`风险判定标准.md`](风险判定标准.md)；股市专业内容清单见 [`股市专业内容清单.md`](股市专业内容清单.md)。

## 数据事实

**快照指针说明：** 运行时只读取 `data/current.json` 指向的快照，当前为 `data/snapshots/scan_2026-12-14.parquet`（3665 行 × 53 列）。`data/scan_latest.parquet` 与 `data/scan_latest_meta.json` 是兼容回退副本，已同步为 2026-12-14；`data/snapshots/scan_2026-10-09.parquet` 仅作为价量回测基线及精确值测试基准保留（3931 行 × 53 列）。

| 项 | 基线快照（2026-10-09） | 当前快照（2026-12-14） |
|---|---|---|
| 截面 | 3931 行 × 53 列 | 3665 行 × 53 列 |
| 候选池来源 | 5573 只过滤后 | 5582 只过滤后 |
| 股息率字段 | **无** | **无** |
| `ret_20_pct` | **无** | **无** |
| PE<0 | 1096 只（27.9%） | 996 只（27.2%） |
| `risk_high >= 1` | 1589 只（40.4%） | 1459 只（39.8%） |
| 行业数 | 128 | 127 |

- `risk_high` 是 0–5 的**条数**，不是布尔值；筛选用 `>= 1`。
- 风险明细缺失（质押/商誉/减持）在基线中为 55.7% / 44.9% / 91.4%；缺失按"未触发"处理，界面会提示。
- 精确值测试只针对基线快照；当前快照只做不变量校验。基线文件在 `data/snapshots/scan_2026-10-09.parquet`。

## 许可证

本项目采用 MIT License，详见 [LICENSE](LICENSE)。

## 安全

- `.env` 保存 API key，已在 `.gitignore` 中排除，不要提交。
- key 曾出现在聊天记录里，项目结束后建议到 DeepSeek 控制台重置。
