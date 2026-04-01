"""
中文数据清洗模块
================
多步清洗：HTML去标签 → 繁简转换 → URL/邮箱去除 → 乱码过滤
→ 中文占比过滤 → 长度过滤 → 广告/垃圾检测

输入：data/detected/zh/ 下的 JSONL
输出：data/cleaned/zh/ 下的 JSONL
"""

import re
import os
import unicodedata
from typing import Dict, List, Optional, Tuple
from tqdm import tqdm

try:
    from opencc import OpenCC
    HAS_OPENCC = True
except ImportError:
    HAS_OPENCC = False

from src.utils import read_jsonl, write_jsonl, get_all_files, setup_logging


class ChineseCleaner:
    """
    中文文本清洗器。

    按顺序执行：
    1. HTML 标签去除
    2. 繁体转简体（OpenCC）
    3. URL / 邮箱去除
    4. 控制字符去除
    5. Unicode NFKC 归一化
    6. 空白字符归一化
    7. 长度过滤（min/max）
    8. 乱码检测
    9. 中文字符占比过滤
    10. 广告/垃圾内容关键词检测
    """

    def __init__(self, config: Dict):
        """
        Args:
            config: clean_zh 配置字典
        """
        self.min_length = config.get("min_length", 50)
        self.max_length = config.get("max_length", 200000)
        self.min_zh_ratio = config.get("min_zh_ratio", 0.3)
        self.remove_html = config.get("remove_html", True)
        self.t2s = config.get("traditional_to_simplified", True)
        self.remove_urls = config.get("remove_urls", True)
        self.remove_emails = config.get("remove_emails", True)

        # 繁简转换器
        if self.t2s and HAS_OPENCC:
            self.cc = OpenCC("t2s")
        else:
            self.cc = None
            if self.t2s and not HAS_OPENCC:
                logging = setup_logging()
                logging.warning("OpenCC 未安装，跳过繁简转换。pip install opencc-python-reimplemented")

        # 预编译正则
        self.html_re = re.compile(r"<[^>]+>")
        self.url_re = re.compile(r"https?://[^\s<>\"]+|www\.[^\s<>\"]+", re.IGNORECASE)
        self.email_re = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
        self.whitespace_re = re.compile(r"\s+")
        self.control_re = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")

        # 垃圾关键词（可扩展）
        self.spam_keywords = [
            "点击领取", "加微信", "扫码关注", "免费领", "限时优惠",
            "代开发票", "兼职日赚", "在线赌", "赌博",
        ]

    def clean_single(self, text: str) -> Tuple[Optional[str], Optional[str]]:
        """
        清洗单条中文文本。

        Returns:
            (清洗后文本, 丢弃原因)。保留时丢弃原因为 None。
        """
        # 1. 去 HTML
        if self.remove_html:
            text = self.html_re.sub("", text)

        # 2. 繁转简
        if self.cc:
            text = self.cc.convert(text)

        # 3. 去 URL
        if self.remove_urls:
            text = self.url_re.sub("", text)

        # 4. 去邮箱
        if self.remove_emails:
            text = self.email_re.sub("", text)

        # 5. 去控制字符
        text = self.control_re.sub("", text)

        # 6. Unicode 归一化
        text = unicodedata.normalize("NFKC", text)

        # 7. 归一化空白
        text = self.whitespace_re.sub(" ", text).strip()

        # === 过滤 ===

        # 长度
        if len(text) < self.min_length:
            return (None, f"too_short:{len(text)}")
        if len(text) > self.max_length:
            return (None, f"too_long:{len(text)}")

        # 乱码：可打印字符占比 < 80%
        printable = sum(1 for c in text if c.isprintable() or c in "\n\r\t ")
        if printable / max(len(text), 1) < 0.8:
            return (None, "garbled")

        # 中文占比
        zh_chars = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
        zh_ratio = zh_chars / max(len(text), 1)
        if zh_ratio < self.min_zh_ratio:
            return (None, f"low_zh_ratio:{zh_ratio:.3f}")

        # 垃圾内容
        spam_count = sum(1 for kw in self.spam_keywords if kw in text)
        if spam_count >= 2:
            return (None, "spam")

        return (text, None)

    def clean_batch(self, records: List[Dict]) -> Tuple[List[Dict], List[Dict]]:
        """
        批量清洗。

        Returns:
            (保留列表, 丢弃列表)
        """
        kept, discarded = [], []
        for record in tqdm(records, desc="中文清洗"):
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


def run_chinese_cleaning(config: Dict) -> Dict[str, int]:
    """
    执行中文清洗主流程。

    Returns:
        {"total": int, "kept": int, "discarded": int}
    """
    logger = setup_logging()
    paths = config["paths"]
    cleaner = ChineseCleaner(config["clean_zh"])

    stats = {"total": 0, "kept": 0, "discarded": 0}

    input_dir = os.path.join(paths["detected_dir"], "zh")
    input_files = get_all_files(input_dir, ".jsonl")

    if not input_files:
        logger.warning(f"未找到中文检测文件: {input_dir}")
        return stats

    for fp in input_files:
        logger.info(f"清洗: {fp}")
        records = read_jsonl(fp)
        stats["total"] += len(records)

        kept, discarded = cleaner.clean_batch(records)
        stats["kept"] += len(kept)
        stats["discarded"] += len(discarded)

        if kept:
            out = os.path.join(paths["cleaned_dir"], "zh", os.path.basename(fp))
            write_jsonl(kept, out)

        logger.info(f"  保留: {len(kept)}, 丢弃: {len(discarded)}")

    keep_rate = stats["kept"] / max(stats["total"], 1)
    logger.info(f"中文清洗完成: total={stats['total']}, kept={stats['kept']}, "
                f"rate={keep_rate:.2%}")
    return stats