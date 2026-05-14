# AI_Labelling — 工业互联网平台应用标注工具

> 基于 DeepSeek 大模型 + 中文关键词词典，从上市公司年报中自动识别企业是否真正应用了工业互联网平台，输出 0/1 标注的 Excel 提交文件。

---

## 项目背景

本工具面向文本分类标注任务：从数百页上市公司年度报告中，筛选出与"工业互联网"相关的句子（候选句库），再逐句判断句子描述的是 **"已经实际用上了（标注1）"** 还是 **"计划用、对外卖、只研发未落地（标注0）"**。

两阶段全自动流水线，支持**严格**和**包容**两种标注标准自由切换。

---

## 项目结构

```
AI_Labelling/
├── main.py              ← 命令行入口（参数解析 + 流水线调度）
├── keywords.py          ← 核心关键词词典 (117 词 / 7 大类)
├── sentence_splitter.py ← 中文分句 + 关键词匹配 + 上下文窗口提取
├── annotator.py         ← LLM 标注引擎（两种标注标准 Prompt + API 调用）
├── pipeline.py          ← 完整流水线编排（读取→筛选→标注→导出 Excel/CSV/JSON）
├── filename_parser.py   ← 文件名解析（自动提取股票代码 + 年报年份）
├── check_results.py     ← 结果速览工具
├── reports/             ← [输入] 年报 .txt 文件存放目录
└── output/              ← [输出] Excel / CSV / JSON / 汇总报告
```

---

## 核心关键词词典

共收录 **117 个关键词**，覆盖 **7 大类**，按最长匹配优先排序：

| 类别 | 数量 | 示例关键词 |
|------|------|-----------|
| 基础与连接 | 11 | 设备上云、物联网、5G、标识解析、数字化改造 … |
| 平台与数据 | 17 | 工业互联网、云平台、大数据平台、数据中台、数据挖掘 … |
| 智能应用与技术 | 25 | 云计算、边缘计算、数字孪生、人工智能、知识图谱 … |
| 生产与制造 | 18 | 智能制造、智能工厂、预测性维护、工艺优化、远程运维 … |
| 管理与模式创新 | 28 | 数字化转型、数据驱动、网络化协同、个性化定制 … |
| 安全 | 7 | 信息安全、数据安全、应急响应 … |
| 效益 | 11 | 生产效率、良品率、运维成本、客户满意度 … |

---

## 两阶段流水线

### 第一步：关键词筛选（sentence_splitter.py）

- 年报中 `\n` 仅作排版换行，**不以换行符分句**——只以 `。！？` 为句边界
- 双换行（段落边界）→ 替换为 `。` 再处理
- 逐句匹配 117 个关键词词典，命中任意一个即纳入候选句库
- 每条候选句附带前后各 N 句作为上下文窗口

### 第二步：LLM 上下文标注（annotator.py）

- 将候选句 + 上下文 + 匹配关键词送入 DeepSeek-Chat
- 按 7 步严格流程判断 0/1
- 温度设为 `0.0`，确保标注结果一致可复现

---

## 两种标注标准

| | **strict (严格)** | **inclusive (包容)** |
|---|---|---|
| 自身内部应用 | ✅ 1 | ✅ 1 |
| 客户项目中的技术部署 | ❌ 0 | ✅ 1（有部署动词+成效即判1） |
| 纯销售/提供方案 | 0 | 0 |
| 未来计划/规划/推广 | 0 | 0 |
| 平台建设/模型研发 | 0 | 0 |
| 产品功能描述 | 0 | 0 |
| 通用IT系统(ERP/MES) | 0（无工业互联网核心技术搭配时） | 0 |
| 主语非本企业 | 0 | 0 |

**两种标准共用同一套反例排除规则**（未来时态黑名单 22 词、模型研发排除、产品功能描述排除、通用IT系统判别），唯一区别在于客户项目场景。

### was-prompt 判断流程（7步）

```
第1步：检查未来/进行时态/推广/强化词 → 直接判0
第2步：检查是否平台建设/模型研发      → 直接判0
第3步：检查主语是否为本企业            → 直接判0
第4步：检查是否对外服务/客户项目/产品功能 → 直接判0
第5步：检查是否仅通用IT系统            → 直接判0
第6步：检查句子内部是否有应用动词      → 直接判0
第7步：全部通过                        → 判1
```

---

## 大模型配置

| 配置项 | 值 |
|--------|-----|
| 模型 | `deepseek-chat` |
| API 端点 | `https://api.deepseek.com` |
| 调用方式 | OpenAI 兼容接口 |
| 温度 | `0.0`（零随机，确保标注一致） |
| 最大 Token | 300 |
| 重试策略 | 最多 3 次，含指数退避 |

可通过环境变量覆盖：
```bash
export OPENAI_API_KEY="your-key"
export OPENAI_BASE_URL="https://api.deepseek.com"
```

或修改 `annotator.py` 中 `_build_annotation_client()` 的默认值。

---

## 快速开始

首先在annotator.py中添加你的api-key

### 1. 准备年报文件
将 `.txt` 格式的年报放入 `reports0/` 目录。文件命名推荐格式：

```
{股票代码}_{年份}_{公司简称}_{报告全名}_{发布日期}.txt
```

示例：
```
002820_2020_桂发祥_2020年年度报告_2021-03-24.txt
603019_2024_中科曙光_中科曙光2024年年度报告_2025-03-05.txt
```

系统会自动从文件名提取 `股票代码` 和 `年份`；若文件名缺少年份则尝试从正文提取。

### 2. 安装依赖

```bash
pip install openai openpyxl
```

### 3. 运行

```bash
# 完整流水线（严格标准，输出 Excel）
python main.py --reports-dir ./reports --output-dir ./output

# 包容标准（客户项目中的技术部署也计为1）（推荐）
python main.py --reports-dir ./reports --output-dir ./output --standard inclusive

# 仅第一步：关键词筛选候选句（不调 LLM，不花钱）
python main.py --reports-dir ./reports --output-dir ./output --step1-only

# 导出全部格式（JSON + CSV + XLSX）
python main.py --reports-dir ./reports --output-dir ./output --format all

# 自定义 LLM 参数
python main.py --reports-dir ./reports --output-dir ./output \
    --model deepseek-chat --temperature 0.0 --delay 1.0 --context-window 5

# 查看关键词词典
python main.py --show-keywords
```

### 4. 查看结果

```bash
# 自动找到最新的 xlsx 文件并打印内容
python check_results.py

# 指定文件
python check_results.py output/inclusive_annotations_20260502_181301.xlsx
```

---

## 完整命令行参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--reports-dir` | str | `./reports` | 年报 .txt 文件所在目录 |
| `--output-dir` | str | `./output` | 输出目录 |
| `--model` | str | `deepseek-chat` | LLM 模型名称 |
| `--temperature` | float | `0.0` | LLM 温度参数 |
| `--delay` | float | `0.5` | API 调用间隔（秒） |
| `--context-window` | int | `3` | 上下文窗口大小（前后各 N 句） |
| `--format` | str | `xlsx` | 导出格式：`json` / `csv` / `xlsx` / `all` |
| `--standard` | str | `strict` | 标注标准：`strict` / `inclusive` |
| `--step1-only` | flag | — | 仅执行关键词筛选，不调用 LLM |
| `--show-keywords` | flag | — | 显示关键词词典并退出 |

---

## 输出文件

所有输出自动带标准前缀和时间戳：

```
output/
├── strict_annotations_20260429_211214.xlsx    ← Excel 提交文件
├── strict_summary_20260429_211214.txt          ← 汇总统计报告
├── inclusive_annotations_20260502_173936.xlsx
└── inclusive_summary_20260502_173936.txt
```

### Excel 表头

| 句子内容 | 来源文件 | 人工标注标签 | id | year | 匹配关键词 | 匹配类别 | 判断理由 |
|----------|----------|-------------|----|------|-----------|----------|---------|

- 标签列自动着色：**绿色** = 1（已应用）/ **红色** = 0（未应用）
- 蓝色表头 + 冻结首行 + 自动筛选

---

## 模块职责速查

| 模块 | 职责 |
|------|------|
| `keywords.py` | 117 词/7 类关键词词典，长词优先排序 |
| `sentence_splitter.py` | 以 `。！？` 分句，忽略排版换行；匹配关键词；构建上下文窗口 |
| `filename_parser.py` | 从 `股票代码_年份_公司_报告名_日期.txt` 中提取 id 和 year |
| `annotator.py` | 两套 System Prompt + DeepSeek API 调用 + 重试/限流处理 |
| `pipeline.py` | 串联两阶段 + JSON/CSV/XLSX 导出 + 汇总报告生成 |
| `main.py` | 命令行参数解析，调度流水线 |
| `check_results.py` | 快速浏览 xlsx/json 结果 |

---

## 依赖

- Python ≥ 3.10
- `openai` ≥ 1.6 — API 调用
- `openpyxl` ≥ 3.1 — Excel 导出（运行时自动安装）

---

## 许可证

本项目用于学术研究与文本标注任务。

## 结果评估
本项目结果判断情况良好，部分句子可能由于严格的判断条件存在误判，可以进一步修改prompt进行调整。