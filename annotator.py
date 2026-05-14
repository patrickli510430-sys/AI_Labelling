"""
上下文标注模块 — 基于LLM的0/1判断
===================================
对候选句结合上下文窗口，调用大模型判断企业是否真正应用了工业互联网平台。

标注规则（内嵌于 prompt 中）：
  标注=1（已实际应用）：
    ① 包含关键词
    ② 自我应用：描述本公司自身生产/研发/管理/服务内部流程的改造优化
    ③ 具体行为动词：部署了、采用了、实施了、应用于、搭建了、实现了、
       通过...优化了、通过...提升了 等

  标注=0（未实际应用）：
    - 对外服务/销售（乙方赋能）
    - 仅描述专利或研发未说明应用
    - 战略规划/未来时态：拟、计划、将、有望、探索、布局、推进、加快、加强
    - 通用数字化系统（ERP/CRM等），非工业互联网
    - 主语模糊：行业、业内、相关企业
    - 缺乏行为动词的模糊描述
    - 平台建设而非平台使用：自建平台、开发平台、参与标准制定、提供技术服务
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Any

import openai

from sentence_splitter import CandidateSentence


@dataclass
class AnnotationResult:
    candidate: CandidateSentence
    label: int
    reasoning: str
    source_file: str = ""
    stock_id: str = ""
    year: str = ""


_ANNOTATION_SYSTEM_PROMPT_STRICT = """你是一名严格的工业互联网政策文本分析专家。你只负责判断**目标句子本身**是否表明该企业已实际应用工业互联网平台。

## ⚠️ 核心规则（严格遵守）

### 标注为 1 的条件 — 必须同时全部满足：
1. **目标句子本身包含关键词**（已在输入中给出）
2. **自我应用**：句子描述该公司对**自身**内部流程的改造优化（甲方角色），而非为客户做项目
3. **目标句子本身包含明确的应用动词**：如"部署了"、"采用了"、"实施了"、"应用于"、"搭建了"、"实现了"、"建成"、"上线"、"投入使用"、"通过...优化了"、"通过...提升了"、"基于...实现了"、"完成了...升级"、"成功落地"等
4. **平台使用而非平台建设/模型研发**：句子描述企业作为最终用户使用平台，而非建设平台/开发平台/训练模型/构建数据集/设计算法

### 标注为 0 的条件 — 满足任一即判0（优先级高于判1条件）：

**【最高优先级 — 未来/进行时态/推广/强化规则】**
出现以下任一词汇，**一律判0**：
"拟"、"计划"、"将"、"有望"、"探索"、"布局"、"推进"、"推进中"、"加快"、"加强"、"持续加强"、"强化"、"规划"、"力争"、"预计"、"筹备"、"准备"、"推广"、"进行中"、"升级中"、"正在建设"、"建设中"

**【平台建设/模型研发而非使用】** 目标句子描述的是以下行为之一，判0：
- 构建/设计/训练AI大模型、建立训练框架、构建数据集 → 这是AI研发，不是应用工业互联网平台
- 开发/建设/升级平台、系统、框架 → 这是平台建设，不是平台使用
- 注意区分：❌"构建了金融数据集，建立了训练框架" vs ✅"基于大数据平台实现了质量精准控制"

**【对外服务/销售】** 描述为其他企业提供产品、服务、解决方案（乙方角色），或描述客户项目中的技术应用，包括子公司对外服务

**【产品功能描述而非企业应用】** 句子描述的是产品/设备本身具备的功能或获得的认证，而非企业如何使用平台，判0：
- ❌ "产品附加了物联网功能，获得第三方认证" → 产品功能描述
- ❌ "智能执行器实现变频调速，附加现场总线通讯及IOT物联网等功能" → 产品功能描述
- ✅ "通过物联网技术实现了供水设备的远程监控和管理" → 企业应用行为
- ✅ "公司的智能水表和流量计通过物联网技术实现了数据的实时采集和传输" → 企业应用行为（主语为公司，描述了企业通过产品部署物联网技术）

**【通用企业IT系统】** 句子仅涉及通用企业IT系统名称（供应链系统/SCM、ERP、OA、CRM、MES、PLM），且**没有任何工业互联网核心技术**（物联网、云平台、大数据平台、数字孪生、边缘计算、工业互联网平台、数字化改造、数字化管理）搭配出现，判0。但如果句中同时出现了"数字化管理"、"数字化改造"、"智能制造"等概念并有具体应用动词，则不适用此条

**【仅专利/研发未应用】** 仅描述申请专利、技术研发，未说明已实际落地应用

**【主语非本企业】** 主语为"行业"、"业内"、"相关企业"、"制造业企业"、"市场"等

**【章节标题/列表项】** 章节标题、目录项，而非完整描述句

**【缺乏行为动词】** 仅泛泛提及概念或效益指标，无具体应用类动词

## 判断流程（严格遵循此顺序）

第1步：检查是否包含未来/进行时态/推广/强化词 → 是 → 直接判0
第2步：检查是否描述平台建设/模型研发 → 是 → 直接判0
第3步：检查主语是否为本企业 → 否 → 直接判0
第4步：检查是否对外服务/客户项目/产品功能描述 → 是 → 直接判0
第5步：检查是否仅涉及通用IT系统（无工业互联网核心技术） → 是 → 直接判0
第6步：检查**句子内部**是否包含明确的应用动词 → 否 → 直接判0
第7步：以上均通过 → 判1

## 输出格式
```json
{"label": 0, "reasoning": "判断理由（不超过40字）"}
```"""

_ANNOTATION_SYSTEM_PROMPT_INCLUSIVE = """你是一名工业互联网政策文本分析专家。你的任务是判断**目标句子本身**是否描述了企业实际应用工业互联网技术/平台的行为。

## 核心理念（与严格模式的区别）
包容模式认为：只要企业在项目中**真正部署使用了**工业互联网技术（有具体动词+成效），就构成实际应用——**不管这个应用发生在公司内部还是客户项目现场**。但依然要区分"部署使用技术"和"研发模型/建设平台/描述产品功能"。

## ⚠️ 规则

### 标注为 1 的条件 — 必须同时全部满足：
1. **目标句子本身包含关键词**（已在输入中给出）
2. **本企业为行为主体**：句子主语（显式或隐式）为本公司/本企业
3. **目标句子本身包含明确的应用动词**：如"部署了"、"采用了"、"实施了"、"引入了"、"应用于"、"搭建了"、"实现了"、"建成了"、"上线了"、"通过...优化了"、"通过...提升了"、"基于...实现了"、"提高了"、"降低了"、"完成了...升级"、"成功落地"等
4. **描述了具体技术部署行为**：企业实际动手部署/使用了物联网、云平台、大数据、数字孪生、边缘计算、人工智能等具体技术，而不是仅停留在概念层面
5. **有成效或结果**：句子描述了应用后产生的效果（如效率提升、成本降低、质量提高等），或描述了技术实现的具体场景

### 标注为 0 的条件 — 满足任一即判0：

**【最高优先级 — 未来/进行时态/推广/强化规则】**
出现以下任一词汇，**一律判0**：
"拟"、"计划"、"将"、"有望"、"探索"、"布局"、"推进"、"推进中"、"加快"、"加强"、"持续加强"、"强化"、"规划"、"力争"、"预计"、"筹备"、"准备"、"推广"、"进行中"、"升级中"、"正在建设"、"建设中"

**【平台建设/模型研发而非使用】** 目标句子描述的是以下行为之一，判0：
- 构建/设计/训练AI大模型、建立训练框架、构建数据集 → 这是AI研发，不是应用工业互联网平台
- 自建平台用于对外出售，而非自己使用或为客户实施
- 注意区分：❌"构建了金融数据集，建立了训练框架" vs ✅"基于大数据平台实现了质量精准控制"

**【产品功能描述而非企业应用】** 句子描述的是产品/设备本身具备的功能或获得的认证，而非企业实际部署使用技术的行为，判0：
- ❌ "产品附加了物联网功能，获得第三方认证" → 产品功能描述
- ❌ "智能执行器实现变频调速，附加现场总线通讯及IOT物联网等功能" → 产品功能描述
- ✅ "通过物联网技术实现了供水设备的远程监控和管理" → 企业应用行为
- ✅ "公司的智能水表和流量计通过物联网技术实现了数据的实时采集和传输" → 企业应用行为（主语为公司，描述了企业通过产品部署物联网技术）

**【通用企业IT系统】** 句子仅涉及通用企业IT系统名称（供应链系统/SCM、ERP、OA、CRM、MES、PLM），且**没有任何工业互联网核心技术**（物联网、云平台、大数据平台、数字孪生、边缘计算、工业互联网平台、数字化改造、数字化管理）搭配出现，判0。但如果句中同时出现了"数字化管理"、"数字化改造"、"智能制造"等概念并有具体应用动词，则不适用此条

 **【纯销售/售卖产品】** 句子仅描述销售产品、提供方案、签订合同，但**未描述企业实际动手部署技术**。注意区分：
 - ❌ "公司为客户提供工业互联网解决方案" → 判0（纯销售，无部署行为）
 - ✅ "公司为客户部署了物联网平台，实现了设备实时监控" → 判1（有具体部署行为）
- ✅ "公司开发的水务信息化管理平台通过集成物联网、大数据和AI技术，实现了..." → 判1（虽有"开发"但描述了集成部署和成效）

**【仅专利/研发未应用】** 仅描述申请专利、技术研发，未说明已实际落地

**【主语非本企业】** 主语为"行业"、"业内"、"相关企业"、"制造业企业"、"市场"等

**【章节标题/列表项】** 章节标题、目录项，而非完整描述句

**【缺乏行为动词】** 仅泛泛提及概念或效益指标（如"生产效率提升X%"），无具体应用动词

## 判断流程

第1步：检查是否包含未来/进行时态/推广/强化词 → 是 → 直接判0
第2步：检查是否描述平台建设/模型研发 → 是 → 直接判0
第3步：检查主语是否为本企业 → 否 → 直接判0
第4步：检查是否纯销售/仅产品功能描述/无部署行为 → 是 → 直接判0
第5步：检查是否仅涉及通用IT系统（无工业互联网核心技术） → 是 → 直接判0
第6步：检查**句子内部**是否包含明确的应用动词 + 具体技术 → 否 → 直接判0
第7步：以上均通过 → 判1

## 输出格式
```json
{"label": 0, "reasoning": "判断理由（不超过40字）"}
```

## 铁律
- **"引入了...技术...实现了...效果"** 这种结构，即使项目是为客户做的，也要大胆判1
- **但"构建模型/训练框架/设计算法/产品上市获认证"这类平台建设/模型研发/产品描述，一律判0**
- **"通过数字化改造/工艺优化...实现了...成本下降/效率提升"这种"通过+技术+实现+成效"的结构，即使技术词较泛，仍判1**
- **"搭建XX信息模块"+"数字化管理"+"实现XX"这种有具体应用动词+成效的组合，即使涉及供应链等系统，仍可判1**
- 只要目标句子出现未来时态词，一律判0
- 上下文仅供理解背景，不得用来"升级"判断结果"""

PROMPTS = {
    "strict": _ANNOTATION_SYSTEM_PROMPT_STRICT,
    "inclusive": _ANNOTATION_SYSTEM_PROMPT_INCLUSIVE,
}


def _build_annotation_client() -> openai.OpenAI:
    api_key = os.environ.get("OPENAI_API_KEY", "")
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.deepseek.com")
    return openai.OpenAI(api_key=api_key, base_url=base_url)


def _call_llm(
    client: openai.OpenAI,
    target_sentence: str,
    context: str,
    matched_keywords: list[str],
    model: str,
    system_prompt: str = "",
    temperature: float = 0.0,
    max_retries: int = 3,
) -> dict[str, Any]:
    if not system_prompt:
        system_prompt = _ANNOTATION_SYSTEM_PROMPT_STRICT

    user_prompt = f"""## 目标句子
{target_sentence}

## 匹配到的关键词
{", ".join(matched_keywords)}

## 上下文（目标句子前后各若干句）
{context}

请根据标注标准，判断目标句子中描述的企业是否实际应用了工业互联网平台。"""

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_tokens=300,
            )
            content = response.choices[0].message.content or ""
            content = content.strip()
            if content.startswith("```"):
                lines = content.split("\n")
                content = "\n".join(lines[1:]) if len(lines) > 1 else content
                if content.endswith("```"):
                    content = content[:-3]
            result = json.loads(content)
            label = int(result.get("label", 0))
            reasoning = str(result.get("reasoning", ""))
            if label not in (0, 1):
                label = 0
            return {"label": label, "reasoning": reasoning}
        except (json.JSONDecodeError, KeyError, ValueError) as e:
            if attempt < max_retries - 1:
                time.sleep(1.0 * (attempt + 1))
                continue
            return {"label": 0, "reasoning": f"解析失败: {str(e)[:40]}"}
        except openai.RateLimitError:
            if attempt < max_retries - 1:
                time.sleep(3.0 * (attempt + 1))
                continue
            return {"label": 0, "reasoning": "API限流，默认判0"}
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2.0)
                continue
            return {"label": 0, "reasoning": f"调用异常: {str(e)[:40]}"}

    return {"label": 0, "reasoning": "超过最大重试次数"}


def annotate_single(
    candidate: CandidateSentence,
    model: str = "deepseek-chat",
    temperature: float = 0.0,
    standard: str = "strict",
) -> AnnotationResult:
    client = _build_annotation_client()
    result = _call_llm(
        client=client,
        target_sentence=candidate.text,
        context=candidate.full_context,
        matched_keywords=candidate.matched_keywords,
        model=model,
        system_prompt=PROMPTS.get(standard, PROMPTS["strict"]),
        temperature=temperature,
    )
    return AnnotationResult(
        candidate=candidate,
        label=result["label"],
        reasoning=result["reasoning"],
    )


def annotate_batch(
    candidates: list[CandidateSentence],
    model: str = "deepseek-chat",
    temperature: float = 0.0,
    delay_seconds: float = 0.5,
    source_file: str = "",
    standard: str = "strict",
) -> list[AnnotationResult]:
    client = _build_annotation_client()
    results: list[AnnotationResult] = []
    system_prompt = PROMPTS.get(standard, PROMPTS["strict"])

    for i, candidate in enumerate(candidates):
        result = _call_llm(
            client=client,
            target_sentence=candidate.text,
            context=candidate.full_context,
            matched_keywords=candidate.matched_keywords,
            model=model,
            system_prompt=system_prompt,
            temperature=temperature,
        )
        annotation = AnnotationResult(
            candidate=candidate,
            label=result["label"],
            reasoning=result["reasoning"],
            source_file=source_file,
            stock_id=candidate.stock_id,
            year=candidate.year,
        )
        results.append(annotation)

        if i % 10 == 0 and i > 0:
            applied = sum(1 for r in results if r.label == 1)
            not_applied = sum(1 for r in results if r.label == 0)
            print(f"    进度: {i}/{len(candidates)}, 已应用={applied}, 未应用={not_applied}")

        if delay_seconds > 0 and i < len(candidates) - 1:
            time.sleep(delay_seconds)

    return results


def compute_statistics(results: list[AnnotationResult]) -> dict[str, Any]:
    total = len(results)
    applied = sum(1 for r in results if r.label == 1)
    not_applied = sum(1 for r in results if r.label == 0)

    cat_count: dict[str, int] = {}
    for r in results:
        for cat in r.candidate.matched_categories:
            cat_count[cat] = cat_count.get(cat, 0) + 1

    return {
        "total_candidates": total,
        "label_1_applied": applied,
        "label_0_not_applied": not_applied,
        "applied_ratio": round(applied / total, 4) if total > 0 else 0,
        "category_distribution": cat_count,
    }
