"""
文件名解析模块
==============
从年报 .txt 文件名中自动提取企业股票代码（id）和年报年份（year）。

支持的命名格式：
  - 000001.txt           → id=000001, year 从内容提取或留空
  - 000001_2024.txt      → id=000001, year=2024
  - 0000012024.txt       → id=000001, year=2024
  - 600000_2023.txt      → id=600000, year=2023
  - 公司简称_000001_2024.txt → id=000001, year=2024
"""

from __future__ import annotations

import re
from pathlib import Path

_STOCK_CODE_PATTERN = re.compile(r"(\d{6})")
_YEAR_PATTERN = re.compile(r"(20[12]\d)")


def parse_filename(filepath: str | Path) -> tuple[str, str]:
    """
    从文件名解析 (stock_id, year)。

    命名格式: {股票代码}_{年份}_{公司简称}_{报告全名}_{发布日期}.txt
    例: "002820_2020_桂发祥_2020年年度报告_2021-03-24.txt"
        → id=002820, year=2020

    年份取紧跟股票代码之后的第一个4位数字，
    避免被末尾发布日期(如 2021-03-24)中的年份覆盖。
    """
    stem = Path(filepath).stem

    parts_raw = re.split(r"[_\-]", stem)
    parts_raw = [p for p in parts_raw if p]

    stock_id = ""
    year = ""

    stock_idx = -1
    for i, part in enumerate(parts_raw):
        if _STOCK_CODE_PATTERN.fullmatch(part):
            stock_id = part
            stock_idx = i
            break

    if stock_idx >= 0:
        for j in range(stock_idx + 1, len(parts_raw)):
            if _YEAR_PATTERN.fullmatch(parts_raw[j]) and len(parts_raw[j]) == 4:
                year = parts_raw[j]
                break

    if not stock_id:
        m = _STOCK_CODE_PATTERN.search(stem)
        if m:
            stock_id = m.group(1)
    if not year:
        m = _YEAR_PATTERN.search(stem)
        if m:
            year = m.group(1)

    return stock_id, year


def try_extract_year_from_content(text: str) -> str:
    """
    从年报正文尝试提取年份。
    常见格式: "2024年度报告" / "报告期：2024年" / "2024年年度报告"
    """
    patterns = [
        r"(20[12]\d)年度报告",
        r"(20[12]\d)年年度报告",
        r"报告期[：:]\s*(20[12]\d)",
        r"截至20(20[12]\d)年",
    ]
    for pat in patterns:
        m = re.search(pat, text)
        if m:
            return m.group(1)
    return ""
