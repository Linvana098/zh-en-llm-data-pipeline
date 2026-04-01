"""
防污染检测模块
==============
检测训练语料中是否包含常见 benchmark 测试集的文本片段。

算法：
1. 收集 benchmark 测试集文本（MMLU, HellaSwag 等）
2. 提取所有 n-gram 构建索引
3. 对训练语料逐条检测，计算与 benchmark 的 n-gram 重叠率
4. 超过阈值的文本标记为污染并移除

输入：data/deduped/{zh,en}/ 或 data/ppl_scored/{zh,en}/
输出：data/decontaminated/{zh,en}/
"""

import os
import re
from typing import Dict, List, Set, Tuple
from collections import defaultdict
from tqdm import tqdm

from src.utils import read_jsonl, write_jsonl, get_all_files, setup_logging


class Decontaminator:
    """
    基于 n-gram 的防污染检测器。

    构建 benchmark 的 n-gram 索引，检测训练数据中的重叠。
    """

    def __init__(self, ngram_size: int = 13):
        """
        Args:
            ngram_size: n-gram 大小（13 是常用值，平衡精度和误报）
        """
        self.ngram_size = ngram_size
        self.benchmark_ngrams: Set[str] = set()

    def _extract_ngrams(self, text: str) -> List[str]:
        """提取文本的字符级 n-gram。"""
        text = re.sub(r'\s+', ' ', text.lower().strip())
        if len(text) < self.ngram_size:
            return []
        return [text[i:i + self.ngram_size] for i in range(len(text) - self.ngram_size + 1)]

    def build_benchmark_index(self, benchmark_dir: str) -> int:
        """
        从 benchmark 目录构建 n-gram 索引。

        支持 .jsonl（含 "text"/"question" 字段）和 .txt 文件。

        Returns:
            索引中的 n-gram 总数
        """
        logger = setup_logging()

        # 读取 JSONL 文件
        jsonl_files = get_all_files(benchmark_dir, ".jsonl")
        for fp in jsonl_files:
            records = read_jsonl(fp)
            for r in records:
                text = r.get("text", "") or r.get("question", "") or r.get("input", "")
                if text:
                    ngrams = self._extract_ngrams(text)
                    self.benchmark_ngrams.update(ngrams)
            logger.info(f"  加载 benchmark: {fp} ({len(records)} 条)")

        # 读取 TXT 文件
        txt_files = get_all_files(benchmark_dir, ".txt")
        for fp in txt_files:
            with open(fp, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        ngrams = self._extract_ngrams(line)
                        self.benchmark_ngrams.update(ngrams)
            logger.info(f"  加载 benchmark: {fp}")

        logger.info(f"  Benchmark n-gram 索引: {len(self.benchmark_ngrams)} 条")
        return len(self.benchmark_ngrams)

    def check_contamination(self, text: str, overlap_threshold: float) -> Tuple[bool, float]:
        """
        检测单条文本是否被污染。

        Returns:
            (是否污染, 重叠率)
        """
        ngrams = self._extract_ngrams(text)
        if not ngrams:
            return (False, 0.0)

        overlap_count = sum(1 for ng in ngrams if ng in self.benchmark_ngrams)
        overlap_ratio = overlap_count / len(ngrams)

        return (overlap_ratio >= overlap_threshold, overlap_ratio)

    def decontaminate_records(
        self, records: List[Dict], overlap_threshold: float,
    ) -> Tuple[List[Dict], List[Dict], Dict]:
        """
        对记录列表执行防污染检测。

        Returns:
            (干净记录, 污染记录, 统计信息)
        """
        clean = []
        contaminated = []

        for record in tqdm(records, desc="防污染检测"):
            text = record.get("text", "")
            is_contaminated, overlap_ratio = self.check_contamination(text, overlap_threshold)

            if is_contaminated:
                record["contamination_ratio"] = round(overlap_ratio, 4)
                record["discard_reason"] = f"contaminated:{overlap_ratio:.4f}"
                contaminated.append(record)
            else:
                record["contamination_ratio"] = round(overlap_ratio, 4)
                clean.append(record)

        stats = {
            "total": len(records),
            "clean": len(clean),
            "contaminated": len(contaminated),
            "contamination_rate": len(contaminated) / max(len(records), 1),
        }

        return clean, contaminated, stats


def run_decontamination(config: Dict) -> Dict:
    """
    执行防污染主流程。

    优先读取 ppl_scored 目录（如有），否则读取 deduped 目录。

    Returns:
        {"zh": {...}, "en": {...}}
    """
    logger = setup_logging()
    paths = config["paths"]
    decontam_config = config["decontaminate"]

    # 构建 benchmark 索引
    decontaminator = Decontaminator(
        ngram_size=decontam_config.get("ngram_size", 13)
    )

    benchmark_dir = paths["benchmarks_dir"]
    if os.path.exists(benchmark_dir) and get_all_files(benchmark_dir):
        decontaminator.build_benchmark_index(benchmark_dir)
    else:
        logger.warning(
            f"未找到 benchmark 数据: {benchmark_dir}\n"
            f"请将 C-Eval/MMLU/HellaSwag 等测试集放入该目录。\n"
            f"跳过防污染步骤，直接复制数据。"
        )
        # 没有 benchmark 则直接复制
        for lang in ["zh", "en"]:
            # 优先 ppl_scored，其次 deduped
            ppl_dir = os.path.join(paths["ppl_scored_dir"], lang)
            dedup_dir = os.path.join(paths["deduped_dir"], lang)
            src_dir = ppl_dir if get_all_files(ppl_dir, ".jsonl") else dedup_dir

            for fp in get_all_files(src_dir, ".jsonl"):
                records = read_jsonl(fp)
                out = os.path.join(paths["decontaminated_dir"], lang, os.path.basename(fp))
                write_jsonl(records, out)
                logger.info(f"  直接复制: {fp} → {out} ({len(records)} 条)")

        return {"status": "skipped_no_benchmark"}

    all_stats = {}

    for lang in ["zh", "en"]:
        logger.info(f"\n{'='*50}")
        logger.info(f"防污染检测 [{lang}]")

        # 优先读 ppl_scored，其次 deduped
        ppl_dir = os.path.join(paths["ppl_scored_dir"], lang)
        dedup_dir = os.path.join(paths["deduped_dir"], lang)

        ppl_files = get_all_files(ppl_dir, ".jsonl")
        dedup_files = get_all_files(dedup_dir, ".jsonl")

        if ppl_files:
            input_files = ppl_files
            logger.info(f"  数据源: ppl_scored/{lang}/")
        elif dedup_files:
            input_files = dedup_files
            logger.info(f"  数据源: deduped/{lang}/")
        else:
            logger.warning(f"  未找到输入文件，跳过")
            all_stats[lang] = {"status": "no_input"}
            continue

        all_records = []
        for fp in input_files:
            all_records.extend(read_jsonl(fp))
        logger.info(f"  总文档数: {len(all_records)}")

        if lang == 'zh':
            overlap_threshold = decontam_config.get("zh_overlap_threshold", 0.02)
        else:
            overlap_threshold = decontam_config.get("en_overlap_threshold", 0.3)

        clean, contaminated, stats = decontaminator.decontaminate_records(all_records, overlap_threshold)

        out_path = os.path.join(
            paths["decontaminated_dir"], lang, "", f"{lang}_decontaminated.jsonl"
        )
        write_jsonl(clean, out_path)

        logger.info(f"  干净: {stats['clean']}, 污染: {stats['contaminated']}, "
                    f"率: {stats['contamination_rate']:.4%}")

        all_stats[lang] = stats

    return all_stats