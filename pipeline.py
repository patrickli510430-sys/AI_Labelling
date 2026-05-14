"""
主流水线 — 年报批量处理与标注
==============================
完整的"读取 → 分句 → 关键词筛选 → LLM标注 → 输出"流水线。

输出支持 JSON / CSV / XLSX 三种格式。
XLSX 提交字段: 句子内容 | 来源文件 | 人工标注标签 | id（股票代码） | year（年份）
"""

from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path

from sentence_splitter import CandidateSentence, extract_candidates_from_file
from annotator import (
    AnnotationResult,
    annotate_batch,
    compute_statistics,
)
from filename_parser import parse_filename, try_extract_year_from_content


def discover_reports(directory: str) -> list[Path]:
    folder = Path(directory)
    if not folder.exists():
        raise FileNotFoundError(f"目录不存在: {directory}")
    files = sorted(folder.glob("*.txt"))
    if not files:
        raise FileNotFoundError(f"目录中未找到 .txt 文件: {directory}")
    return files


def _resolve_stock_info(filepath: Path) -> tuple[str, str]:
    """
    从文件名解析股票代码和年份；若文件名无年份则尝试从内容提取。
    返回 (stock_id, year)。
    """
    stock_id, year = parse_filename(filepath)
    if not year:
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                head = f.read(3000)
            year = try_extract_year_from_content(head)
        except Exception:
            year = ""
    return stock_id, year


def run_step1_extraction(
    report_files: list[Path],
    context_window: int = 3,
) -> list[tuple[str, list[CandidateSentence]]]:
    """第一步：从所有年报中提取候选句（附带股票代码和年份）"""
    all_results: list[tuple[str, list[CandidateSentence]]] = []

    for fp in report_files:
        stock_id, year = _resolve_stock_info(fp)
        id_info = f" [{stock_id}/{year}]" if stock_id else ""
        print(f"  📄 处理: {fp.name}{id_info}")
        candidates = extract_candidates_from_file(
            str(fp),
            context_window=context_window,
            stock_id=stock_id,
            year=year,
        )
        all_results.append((fp.name, candidates))
        print(f"     → 候选句: {len(candidates)} 条")

    total = sum(len(c) for _, c in all_results)
    print(f"\n  ✅ 第一步完成: 共 {total} 条候选句，来自 {len(report_files)} 份年报\n")
    return all_results


def run_step2_annotation(
    all_candidates: list[tuple[str, list[CandidateSentence]]],
    model: str = "deepseek-chat",
    temperature: float = 0.0,
    delay_seconds: float = 0.5,
    standard: str = "strict",
) -> list[AnnotationResult]:
    """第二步：对所有候选句进行 LLM 标注"""
    all_annotations: list[AnnotationResult] = []

    for filename, candidates in all_candidates:
        if not candidates:
            continue
        print(f"  🤖 标注: {filename} ({len(candidates)} 条候选句)")
        results = annotate_batch(
            candidates,
            model=model,
            temperature=temperature,
            delay_seconds=delay_seconds,
            source_file=filename,
            standard=standard,
        )
        all_annotations.extend(results)

    applied = sum(1 for r in all_annotations if r.label == 1)
    not_applied = sum(1 for r in all_annotations if r.label == 0)
    print(f"\n  ✅ 第二步完成: 已应用={applied}, 未应用={not_applied}\n")
    return all_annotations


def _build_record(r: AnnotationResult) -> dict:
    return {
        "句子内容": r.candidate.text,
        "来源文件": r.source_file,
        "人工标注标签": r.label,
        "标签说明": "已实际应用" if r.label == 1 else "未实际应用",
        "id": r.stock_id,
        "year": r.year,
        "匹配关键词": "|".join(r.candidate.matched_keywords),
        "匹配类别": "|".join(r.candidate.matched_categories),
        "判断理由": r.reasoning,
    }


def export_json(
    annotations: list[AnnotationResult],
    output_path: str,
) -> None:
    records: list[dict] = []
    for r in annotations:
        records.append({
            "source_file": r.source_file,
            "stock_id": r.stock_id,
            "year": r.year,
            "sentence_index": r.candidate.sentence_index,
            "text": r.candidate.text,
            "matched_keywords": r.candidate.matched_keywords,
            "matched_categories": r.candidate.matched_categories,
            "context": r.candidate.full_context,
            "label": r.label,
            "label_desc": "已实际应用" if r.label == 1 else "未实际应用",
            "reasoning": r.reasoning,
        })
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    print(f"  📝 JSON 结果已导出: {output_path} ({len(records)} 条)")


def export_csv(
    annotations: list[AnnotationResult],
    output_path: str,
) -> None:
    fieldnames = [
        "source_file", "stock_id", "year", "sentence_index", "text",
        "matched_keywords", "matched_categories", "label", "label_desc", "reasoning",
    ]
    with open(output_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in annotations:
            writer.writerow({
                "source_file": r.source_file,
                "stock_id": r.stock_id,
                "year": r.year,
                "sentence_index": r.candidate.sentence_index,
                "text": r.candidate.text,
                "matched_keywords": "|".join(r.candidate.matched_keywords),
                "matched_categories": "|".join(r.candidate.matched_categories),
                "label": r.label,
                "label_desc": "已实际应用" if r.label == 1 else "未实际应用",
                "reasoning": r.reasoning,
            })
    print(f"  📊 CSV 结果已导出: {output_path} ({len(annotations)} 条)")


def export_xlsx(
    annotations: list[AnnotationResult],
    output_path: str,
) -> None:
    """
    导出 Excel(.xlsx) —— 最终提交格式。
    表头: 句子内容 | 来源文件 | 人工标注标签 | id | year
    附: 匹配关键词 | 匹配类别 | 判断理由
    """
    try:
        import openpyxl
        from openpyxl.styles import Font, Alignment, Border, Side, PatternFill
    except ImportError:
        print("  ⚠️  openpyxl 未安装，正在尝试安装...")
        import subprocess, sys
        subprocess.check_call([sys.executable, "-m", "pip", "install", "openpyxl", "-q"])
        import openpyxl
        from openpyxl.styles import Font, Alignment, Border, Side, PatternFill

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "标注结果"

    headers = ["句子内容", "来源文件", "人工标注标签", "id", "year", "匹配关键词", "匹配类别", "判断理由"]

    header_font = Font(name="微软雅黑", bold=True, size=11, color="FFFFFF")
    header_fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
    header_alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    thin_border = Border(
        left=Side(style="thin"),
        right=Side(style="thin"),
        top=Side(style="thin"),
        bottom=Side(style="thin"),
    )
    label_font = Font(name="微软雅黑", size=10)
    label_1_fill = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")
    label_0_fill = PatternFill(start_color="FFC7CE", end_color="FFC7CE", fill_type="solid")
    text_alignment = Alignment(vertical="top", wrap_text=True)

    for col_idx, header in enumerate(headers, 1):
        cell = ws.cell(row=1, column=col_idx, value=header)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = header_alignment
        cell.border = thin_border

    for row_idx, r in enumerate(annotations, 2):
        record = _build_record(r)
        values = [
            record["句子内容"],
            record["来源文件"],
            record["人工标注标签"],
            record["id"],
            record["year"],
            record["匹配关键词"],
            record["匹配类别"],
            record["判断理由"],
        ]
        for col_idx, value in enumerate(values, 1):
            cell = ws.cell(row=row_idx, column=col_idx, value=value)
            cell.font = label_font
            cell.alignment = text_alignment
            cell.border = thin_border

        label_cell = ws.cell(row=row_idx, column=3)
        label_cell.alignment = Alignment(horizontal="center", vertical="top")
        if r.label == 1:
            label_cell.fill = label_1_fill
        else:
            label_cell.fill = label_0_fill

    col_widths = [55, 22, 14, 12, 10, 30, 22, 35]
    for col_idx, width in enumerate(col_widths, 1):
        ws.column_dimensions[openpyxl.utils.get_column_letter(col_idx)].width = width

    ws.auto_filter.ref = f"A1:H{len(annotations) + 1}"
    ws.freeze_panes = "A2"

    wb.save(output_path)
    print(f"  📗 Excel 结果已导出: {output_path} ({len(annotations)} 条)")


def export_summary(
    annotations: list[AnnotationResult],
    output_path: str,
    report_count: int,
    standard: str = "strict",
) -> None:
    stats = compute_statistics(annotations)

    per_file: dict[str, dict] = {}
    for r in annotations:
        fname = r.source_file
        if fname not in per_file:
            per_file[fname] = {"total": 0, "applied": 0, "not_applied": 0, "stock_id": r.stock_id, "year": r.year}
        per_file[fname]["total"] += 1
        if r.label == 1:
            per_file[fname]["applied"] += 1
        else:
            per_file[fname]["not_applied"] += 1

    standard_label = "严格标准(仅自身应用)" if standard == "strict" else "包容标准(含客户项目部署)"

    lines: list[str] = []
    lines.append("=" * 65)
    lines.append(f"  工业互联网平台应用标注 — 汇总报告 [{standard_label}]")
    lines.append("=" * 65)
    lines.append(f"  年报数量:       {report_count}")
    lines.append(f"  候选句总数:     {stats['total_candidates']}")
    lines.append(f"  已实际应用(1):  {stats['label_1_applied']} ({stats['applied_ratio']:.1%})")
    lines.append(f"  未实际应用(0):  {stats['label_0_not_applied']}")
    lines.append("")
    lines.append("  按年报统计:")
    for fname, fs in per_file.items():
        ratio = fs["applied"] / fs["total"] if fs["total"] > 0 else 0
        sid = f" [{fs['stock_id']}/{fs['year']}]" if fs["stock_id"] else ""
        lines.append(
            f"    {fname:<35s}{sid:<18s}"
            f"总计{fs['total']:>4d}  应用{fs['applied']:>4d} ({ratio:.1%})"
        )
    lines.append("")
    lines.append("  按类别分布（候选句数）:")
    for cat, count in sorted(stats["category_distribution"].items(), key=lambda x: -x[1]):
        lines.append(f"    {cat}: {count}")
    lines.append("=" * 65)

    report = "\n".join(lines)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"  📋 汇总报告已导出: {output_path}")
    print(report)


def run_pipeline(
    reports_dir: str,
    output_dir: str,
    model: str = "deepseek-chat",
    temperature: float = 0.0,
    delay_seconds: float = 0.5,
    context_window: int = 3,
    export_format: str = "xlsx",
    standard: str = "strict",
) -> list[AnnotationResult]:
    """
    完整流水线：读取年报目录 → 提取候选句 → LLM标注 → 导出结果

    Args:
        reports_dir: 年报 .txt 文件所在目录
        output_dir: 输出目录
        model: LLM 模型名称
        temperature: LLM 温度参数
        delay_seconds: 每次 API 调用之间的延迟（秒）
        context_window: 候选句上下文窗口大小（前后各N句）
        export_format: 导出格式 "json" / "csv" / "xlsx" / "all"
        standard: 标注标准 "strict" (严格/只算自身应用) / "inclusive" (包容/含客户项目中的技术部署)
    """
    start_time = time.time()

    print("=" * 60)
    print("  工业互联网平台应用标注流水线")
    print("=" * 60)
    print(f"  年报目录:   {reports_dir}")
    print(f"  输出目录:   {output_dir}")
    print(f"  LLM模型:    {model}")
    print(f"  标注标准:   {standard}")
    print(f"  上下文窗口: 前后各{context_window}句")
    print(f"  调用间隔:   {delay_seconds}s")
    print()

    os.makedirs(output_dir, exist_ok=True)

    # ── 第一步：筛选候选句 ──
    print("━" * 40)
    print("  第一步：关键词筛选候选句")
    print("━" * 40)
    report_files = discover_reports(reports_dir)
    print(f"  发现 {len(report_files)} 份年报\n")
    step1_results = run_step1_extraction(report_files, context_window)

    # ── 第二步：LLM 标注 ──
    print("━" * 40)
    print("  第二步：LLM上下文标注")
    print("━" * 40)
    annotations = run_step2_annotation(
        step1_results,
        model=model,
        temperature=temperature,
        delay_seconds=delay_seconds,
        standard=standard,
    )

    # ── 导出 ──
    ts = time.strftime("%Y%m%d_%H%M%S")

    if export_format in ("json", "all"):
        export_json(annotations, os.path.join(output_dir, f"{standard}_annotations_{ts}.json"))
    if export_format in ("csv", "all"):
        export_csv(annotations, os.path.join(output_dir, f"{standard}_annotations_{ts}.csv"))
    if export_format in ("xlsx", "all"):
        export_xlsx(annotations, os.path.join(output_dir, f"{standard}_annotations_{ts}.xlsx"))

    export_summary(annotations, os.path.join(output_dir, f"{standard}_summary_{ts}.txt"), len(report_files), standard)

    elapsed = time.time() - start_time
    print(f"\n  ⏱️  总耗时: {elapsed:.1f}s")
    return annotations
