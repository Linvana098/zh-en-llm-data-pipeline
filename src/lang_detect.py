"""
语言检测模块
============
使用 langid 模型对文本进行语言识别，
将中文和英文文本分流到不同目录。

输入：data/raw/ 下的 JSONL 文件
输出：data/detected/zh/ 和 data/detected/en/ 下的 JSONL 文件

依赖：
- langid
"""

import os
import langid
from typing import Dict, List, Tuple
from tqdm import tqdm

from src.utils import read_jsonl, write_jsonl, get_all_files, setup_logging


class LanguageDetector:
    """
    基于 langid 的语言检测器。
    对文本进行语言分类，仅保留中文（zh）和英文（en）。
    """

    def __init__(
        self,
        confidence_threshold: float = -40,
        supported_langs: List[str] = None
    ):
        """
        Args:
            confidence_threshold: 置信度阈值（大于此值丢弃）
            supported_langs: 支持的语言代码列表
        """

        self.confidence_threshold = confidence_threshold
        self.supported_langs = supported_langs or ["zh", "en"]

    def detect(self, text: str) -> Tuple[str, float]:
        """
        检测单条文本的语言。

        取文本前 500 字符进行检测。

        Args:
            text: 输入文本

        Returns:
            (语言代码, 置信度[对数概率])，如 ("zh", -28.12)
        """
        text_clean = text.replace("\n", " ").strip()
        if not text_clean:
            return "unknown", 0.0

        # 截取前500个字符，足以判断语言
        sample = text_clean[:500]
        langid.set_languages(self.supported_langs)
        label, score = langid.classify(sample)
        return label, score

    def filter_and_split(self, records: List[Dict]) -> Dict[str, List[Dict]]:
        """
        对记录列表进行语言检测和分流。

        Args:
            records: 字典列表，每个字典必须含 "text" 字段

        Returns:
            {"zh": [...], "en": [...], "discarded": [...]}
        """
        result = {lang: [] for lang in self.supported_langs}
        result["discarded"] = []

        for record in tqdm(records, desc="语言检测"):
            text = record.get("text", "")
            lang, score = self.detect(text)

            if lang in self.supported_langs and score < self.confidence_threshold:
                record["detected_lang"] = lang
                record["lang_score"] = round(score, 4)
                result[lang].append(record)
            else:
                record["detected_lang"] = lang
                record["lang_score"] = round(score, 4)
                record["discard_reason"] = f"lang={lang}, score={score:.4f}"
                result["discarded"].append(record)

        return result


def run_language_detection(config: Dict) -> Dict[str, int]:
    """
    执行语言检测主流程。

    读取 data/raw/ 下所有 JSONL → 语言检测 → 分流到 data/detected/{zh,en}/

    Returns:
        {"zh_count": int, "en_count": int, "discarded_count": int}
    """
    logger = setup_logging()
    paths = config["paths"]
    lang_config = config["lang_detect"]

    detector = LanguageDetector(
        confidence_threshold=lang_config["confidence_threshold"],
        supported_langs=lang_config["supported_langs"]
    )

    stats = {"zh_count": 0, "en_count": 0, "discarded_count": 0}

    # 获取所有原始语料文件（中文+英文目录）
    raw_files = (
        get_all_files(os.path.join(paths["raw_dir"], "chinese"), ".jsonl") +
        get_all_files(os.path.join(paths["raw_dir"], "english"), ".jsonl")
    )

    if not raw_files:
        logger.warning(
            "未找到原始语料文件！\n"
            "请将 JSONL 文件放入 data/raw/chinese/ 或 data/raw/english/\n"
            "或先运行: python scripts/00_download_data.py 生成示例数据"
        )
        return stats

    for file_path in raw_files:
        logger.info(f"处理: {file_path}")
        file_name = os.path.basename(file_path)
        records = read_jsonl(file_path)

        if not records:
            logger.warning(f"  文件为空，跳过")
            continue

        result = detector.filter_and_split(records)

        for lang in ["zh", "en"]:
            if result[lang]:
                out_path = os.path.join(paths["detected_dir"], lang, file_name)
                write_jsonl(result[lang], out_path)
                stats[f"{lang}_count"] += len(result[lang])
                logger.info(f"  {lang}: {len(result[lang])} 条 → {out_path}")

        stats["discarded_count"] += len(result["discarded"])
        if result["discarded"]:
            logger.info(f"  丢弃: {len(result['discarded'])} 条")

    logger.info(
        f"语言检测完成: zh={stats['zh_count']}, en={stats['en_count']}, "
        f"discarded={stats['discarded_count']}"
    )
    return stats