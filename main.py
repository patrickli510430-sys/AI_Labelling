"""
工业互联网平台应用标注工具 — 主入口
====================================
使用方式:

    # 完整流水线：筛选 + LLM标注 + 导出 Excel（默认严格标准）
    python main.py --reports-dir ./reports --output-dir ./output

    # 使用包容标准（含客户项目中的技术部署也判1）
    python main.py --reports-dir ./reports --output-dir ./output --standard inclusive

    # 仅做第一步：关键词筛选候选句（不调用LLM）
    python main.py --reports-dir ./reports --output-dir ./output --step1-only

    # 自定义LLM参数
    python main.py --reports-dir ./reports --output-dir ./output \\
        --model deepseek-chat --temperature 0.0 --delay 1.0

    # 导出全部格式（JSON + CSV + XLSX）
    python main.py --reports-dir ./reports --output-dir ./output --format all

    # 仅导出 CSV
    python main.py --reports-dir ./reports --output-dir ./output --format csv

    # 查看关键词词典统计
    python main.py --show-keywords

标注标准说明:
    strict:    严格标准 — 仅企业自身内部应用判1，对外服务/客户项目判0
    inclusive: 包容标准 — 企业实际部署技术即判1，无论自身还是客户项目

文件命名规范（年报 .txt 文件）:
    推荐格式: 股票代码_年份.txt  如 000001_2024.txt / 600000_2023.txt
    也支持:    股票代码.txt     如 000001.txt（年份自动从内容提取）
"""

from __future__ import annotations

import argparse
import os
import sys

from pipeline import run_pipeline


def cmd_show_keywords():
    from keywords import CATEGORIES, ALL_KEYWORDS
    print(f"\n  关键词词典: 共 {len(ALL_KEYWORDS)} 个关键词，分 {len(CATEGORIES)} 类\n")
    for cat in CATEGORIES:
        print(f"  [{cat.name}] ({len(cat.keywords)}个)")
        for kw in cat.keywords:
            print(f"    - {kw}")
        print()


def cmd_step1_only(args: argparse.Namespace):
    reports_dir = args.reports_dir
    output_dir = args.output_dir

    if not os.path.isdir(reports_dir):
        print(f"❌ 年报目录不存在: {reports_dir}")
        sys.exit(1)

    print("=" * 60)
    print("  仅执行第一步：关键词筛选候选句")
    print("=" * 60)
    from pipeline import discover_reports, run_step1_extraction
    import json
    from datetime import datetime

    report_files = discover_reports(reports_dir)
    print(f"  发现 {len(report_files)} 份年报\n")

    step1_results = run_step1_extraction(report_files, args.context_window)

    os.makedirs(output_dir, exist_ok=True)
    records = []
    total = 0
    for filename, candidates in step1_results:
        for c in candidates:
            records.append({
                "source_file": filename,
                "stock_id": c.stock_id,
                "year": c.year,
                "sentence_index": c.sentence_index,
                "text": c.text,
                "matched_keywords": c.matched_keywords,
                "matched_categories": c.matched_categories,
            })
            total += 1

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(output_dir, f"candidates_{ts}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    print(f"\n  ✅ 候选句共 {total} 条，已导出到: {out_path}")


def cmd_run(args: argparse.Namespace):
    reports_dir = args.reports_dir
    output_dir = args.output_dir

    if not os.path.isdir(reports_dir):
        print(f"❌ 年报目录不存在: {reports_dir}")
        sys.exit(1)

    if args.step1_only:
        cmd_step1_only(args)
        return

    run_pipeline(
        reports_dir=reports_dir,
        output_dir=output_dir,
        model=args.model,
        temperature=args.temperature,
        delay_seconds=args.delay,
        context_window=args.context_window,
        export_format=args.format,
        standard=args.standard,
    )


def main():
    parser = argparse.ArgumentParser(
        prog="industrial-annotator",
        description="工业互联网平台应用标注工具 — 从上市公司年报中识别企业是否实际应用了工业互联网平台",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python main.py --reports-dir ./reports --output-dir ./output
  python main.py --reports-dir ./reports --output-dir ./output --step1-only
  python main.py --reports-dir ./reports --output-dir ./output --format csv
  python main.py --show-keywords
        """,
    )
    parser.add_argument(
        "--reports-dir", default="./reports",
        help="年报 .txt 文件所在目录 (默认: ./reports)",
    )
    parser.add_argument(
        "--output-dir", default="./output",
        help="输出目录 (默认: ./output)",
    )
    parser.add_argument(
        "--model", default="deepseek-chat",
        help="LLM 模型名称 (默认: deepseek-chat)",
    )
    parser.add_argument(
        "--temperature", type=float, default=0.0,
        help="LLM 温度参数 (默认: 0.0，低温度确保标注一致)",
    )
    parser.add_argument(
        "--delay", type=float, default=0.5,
        help="API调用间隔秒数 (默认: 0.5)",
    )
    parser.add_argument(
        "--context-window", type=int, default=3,
        help="上下文窗口大小，前后各N句 (默认: 3)",
    )
    parser.add_argument(
        "--format", choices=["json", "csv", "xlsx", "all"], default="xlsx",
        help="导出格式 (默认: xlsx, 选 all 则同时导出 json+csv+xlsx)",
    )
    parser.add_argument(
        "--standard", choices=["strict", "inclusive"], default="strict",
        help="标注标准 (默认: strict=仅自身应用判1; inclusive=含客户项目中的技术部署也判1)",
    )
    parser.add_argument(
        "--step1-only", action="store_true",
        help="仅执行第一步（关键词筛选），不调用LLM标注",
    )
    parser.add_argument(
        "--show-keywords", action="store_true",
        help="显示关键词词典并退出",
    )

    args = parser.parse_args()

    if args.show_keywords:
        cmd_show_keywords()
        return

    cmd_run(args)


if __name__ == "__main__":
    main()
