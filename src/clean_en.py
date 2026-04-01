"""
英文数据清洗模块
================
多步清洗：HTML/boilerplate去除 → URL/邮箱去除 → Unicode归一化
→ 重复行去除 → 英文占比过滤 → 符号占比过滤 → 长度过滤

输入：data/detected/en/ 下的 JSONL
输出：data/cleaned/en/ 下的 JSONL
"""

import re
import os
import unicodedata
from typing import Dict, List, Optional, Tuple
from tqdm import tqdm

from src.utils import read_jsonl, write_jsonl, get_all_files, setup_logging

try:
    from bs4 import BeautifulSoup
    HAS_BS4 = True
except ImportError:
    HAS_BS4 = False


class EnglishCleaner:
    """
    英文文本清洗器。

    按顺序执行：
    1. HTML 去标签（BeautifulSoup / 正则 fallback）
    2. URL / 邮箱去除
    3. 控制字符去除
    4. Unicode NFKC 归一化
    5. 重复行去除
    6. 空白归一化
    7. 长度过滤
    8. 英文字符占比过滤
    9. 符号占比过滤
    10. Boilerplate 检测
    """

    def __init__(self, config: Dict):
        self.min_length = config.get("min_length", 100)
        self.max_length = config.get("max_length", 200000)
        self.min_en_ratio = config.get("min_en_ratio", 0.5)
        self.remove_html = config.get("remove_html", True)
        self.remove_urls = config.get("remove_urls", True)
        self.remove_emails = config.get("remove_emails", True)
        self.max_symbol_ratio = config.get("max_symbol_ratio", 0.3)

        # 预编译正则
        self.html_re = re.compile(r"<[^>]+>")
        self.url_re = re.compile(r"https?://[^\s<>\"]+|www\.[^\s<>\"]+", re.IGNORECASE)
        self.email_re = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
        self.whitespace_re = re.compile(r"\s+")
        self.control_re = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")

        # Boilerplate 关键词
        self.boilerplate_kw = [
            "cookie policy", "privacy policy", "terms of service",
            "all rights reserved", "subscribe to our newsletter",
            "click here to", "sign up for free", "unsubscribe",
            "copyright ©", "powered by wordpress",
        ]

    def _remove_html(self, text: str) -> str:
        """去 HTML 标签（优先 BeautifulSoup，fallback 正则）"""
        if HAS_BS4:
            try:
                return BeautifulSoup(text, "lxml").get_text(separator=" ")
            except Exception:
                pass
        return self.html_re.sub("", text)

    def _remove_repeated_lines(self, text: str) -> str:
        """去除连续重复行（允许最多重复1次）"""
        lines = text.split("\n")
        result = []
        prev = None
        repeat = 0
        for line in lines:
            stripped = line.strip()
            if stripped == prev:
                repeat += 1
                if repeat < 2:
                    result.append(line)
            else:
                repeat = 0
                result.append(line)
            prev = stripped
        return "\n".join(result)

    def clean_single(self, text: str) -> Tuple[Optional[str], Optional[str]]:
        """
        清洗单条英文文本。

        Returns:
            (清洗后文本, 丢弃原因)
        """
        if self.remove_html:
            text = self._remove_html(text)
        if self.remove_urls:
            text = self.url_re.sub("", text)
        if self.remove_emails:
            text = self.email_re.sub("", text)

        text = self.control_re.sub("", text)
        text = unicodedata.normalize("NFKC", text)
        text = self._remove_repeated_lines(text)
        text = self.whitespace_re.sub(" ", text).strip()

        # === 过滤 ===
        if len(text) < self.min_length:
            return (None, f"too_short:{len(text)}")
        if len(text) > self.max_length:
            return (None, f"too_long:{len(text)}")

        # 英文字母占比
        en_chars = sum(1 for c in text if c.isascii() and c.isalpha())
        en_ratio = en_chars / max(len(text), 1)
        if en_ratio < self.min_en_ratio:
            return (None, f"low_en_ratio:{en_ratio:.3f}")

        # 符号占比
        symbols = sum(1 for c in text if not c.isalnum() and not c.isspace())
        sym_ratio = symbols / max(len(text), 1)
        if sym_ratio > self.max_symbol_ratio:
            return (None, f"high_symbol_ratio:{sym_ratio:.3f}")

        # Boilerplate
        text_lower = text.lower()
        bp_count = sum(1 for kw in self.boilerplate_kw if kw in text_lower)
        if bp_count >= 3:
            return (None, "boilerplate")

        return (text, None)

    def clean_batch(self, records: List[Dict]) -> Tuple[List[Dict], List[Dict]]:
        """批量清洗。"""
        kept, discarded = [], []
        for record in tqdm(records, desc="英文清洗"):
            text = record.get("text", "")
            cleaned, reason = self.clean_single(text)
            if cleaned is not None:
                record["text"] = cleaned
                record["text_length"] = len(cleaned)
                kept.append(record)
            else:
                record["discard_reason"] = reason
                discarded.append(record)
        return kept, discarded


def run_english_cleaning(config: Dict) -> Dict[str, int]:
    """
    执行英文清洗主流程。

    Returns:
        {"total": int, "kept": int, "discarded": int}
    """
    logger = setup_logging()
    paths = config["paths"]
    cleaner = EnglishCleaner(config["clean_en"])

    stats = {"total": 0, "kept": 0, "discarded": 0}

    input_dir = os.path.join(paths["detected_dir"], "en")
    input_files = get_all_files(input_dir, ".jsonl")

    if not input_files:
        logger.warning(f"未找到英文检测文件: {input_dir}")
        return stats

    for fp in input_files:
        logger.info(f"清洗: {fp}")
        records = read_jsonl(fp)
        stats["total"] += len(records)

        kept, discarded = cleaner.clean_batch(records)
        stats["kept"] += len(kept)
        stats["discarded"] += len(discarded)

        if kept:
            out = os.path.join(paths["cleaned_dir"], "en", os.path.basename(fp))
            write_jsonl(kept, out)

        logger.info(f"  保留: {len(kept)}, 丢弃: {len(discarded)}")

    keep_rate = stats["kept"] / max(stats["total"], 1)
    logger.info(f"英文清洗完成: total={stats['total']}, kept={stats['kept']}, "
                f"rate={keep_rate:.2%}")
    return stats