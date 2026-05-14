"""
结果查看工具
============
快速查看最新标注结果（JSON 或 XLSX 格式）。
使用方式:
    python check_results.py                    # 自动查找最新文件
    python check_results.py output/annotations_xxx.json
    python check_results.py output/annotations_xxx.xlsx
"""

import json
import sys
from pathlib import Path


def check_json(filepath: str):
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"\n  📄 {Path(filepath).name} — {len(data)} 条记录\n")
    for item in data:
        idx = item.get("sentence_index", "?")
        label = item.get("label", "?")
        sid = item.get("stock_id", "")
        yr = item.get("year", "")
        text = item.get("text", "")[:70]
        reason = item.get("reasoning", "")
        info = f"id={sid} year={yr}" if sid else ""
        print(f"  idx={str(idx):>2} | label={label} | {text}")
        print(f"         {info} | {reason}")
        print()


def check_xlsx(filepath: str):
    import openpyxl
    wb = openpyxl.load_workbook(filepath)
    ws = wb.active
    print(f"\n  📗 {Path(filepath).name} — {ws.max_row - 1} 条记录 (含表头共{ws.max_row}行)\n")
    for row in ws.iter_rows(min_row=2, max_row=ws.max_row, values_only=True):
        sentence = str(row[0])[:70] if row[0] else ""
        fname = row[1] or ""
        label = row[2]
        sid = row[3] or ""
        yr = row[4] or ""
        reason = str(row[7])[:50] if len(row) > 7 and row[7] else ""
        info = f"id={sid} year={yr}" if sid else ""
        print(f"  label={label} | {sentence}")
        print(f"         {fname} | {info} | {reason}")
        print()


def find_latest(directory: str = "output", pattern: str = "annotations_*"):
    files = sorted(Path(directory).glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    # prefer xlsx over json
    xlsx_files = [f for f in files if f.suffix == ".xlsx"]
    if xlsx_files:
        return str(xlsx_files[0])
    return str(files[0]) if files else None


def main():
    if len(sys.argv) > 1:
        filepath = sys.argv[1]
    else:
        for pat in ["annotations_*.xlsx", "annotations_*.json"]:
            filepath = find_latest("output", pat)
            if filepath:
                break
        else:
            print("❌ 未找到标注结果文件 (output/annotations_*)", file=sys.stderr)
            sys.exit(1)

    if filepath.endswith(".xlsx"):
        check_xlsx(filepath)
    elif filepath.endswith(".json"):
        check_json(filepath)
    else:
        print(f"❌ 不支持的文件格式: {filepath}", file=sys.stderr)


if __name__ == "__main__":
    main()
