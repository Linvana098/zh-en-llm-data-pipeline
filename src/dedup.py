"""
去重模块
========
使用 MinHash + LSH 进行近似去重，高效处理大规模文本。

算法流程：
1. 对每条文本提取 n-gram
2. 使用 MinHash 计算文档签名
3. 使用 LSH 索引快速查找相似文档
4. 标记并移除重复文档（保留首次出现的）

输入：data/cleaned/{zh,en}/ 下的 JSONL
输出：data/deduped/{zh,en}/ 下的 JSONL
"""

import os
import re
import hashlib
from typing import Dict, List, Set, Tuple
from tqdm import tqdm
from datasketch import MinHash, MinHashLSH

from src.utils import read_jsonl, write_jsonl, get_all_files, setup_logging


class MinHashDeduplicator:
    """
    基于 MinHash + LSH 的近似去重器。

    Attributes:
        num_perm: MinHash 排列数（越大越精确，越慢）
        threshold: 相似度阈值（大于此值视为重复）
        ngram_size: n-gram 大小
    """

    def __init__(self, num_perm: int = 128, threshold: float = 0.8, ngram_size: int = 5):
        self.num_perm = num_perm
        self.threshold = threshold
        self.ngram_size = ngram_size
        self.lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
        self._inserted_count = 0

    def _get_ngrams(self, text: str) -> List[str]:
        """
        提取文本的 n-gram 序列。

        对于中文：按字符级别提取
        对于英文：先小写分词，再按词级别提取
        """
        # 简单分词：按非字母数字字符分割
        tokens = re.findall(r'\w+', text.lower())
        if len(tokens) < self.ngram_size:
            return [" ".join(tokens)] if tokens else []

        ngrams = []
        for i in range(len(tokens) - self.ngram_size + 1):
            ngram = " ".join(tokens[i:i + self.ngram_size])
            ngrams.append(ngram)
        return ngrams

    def _compute_minhash(self, text: str) -> MinHash:
        """计算文本的 MinHash 签名。"""
        m = MinHash(num_perm=self.num_perm)
        ngrams = self._get_ngrams(text)
        for ng in ngrams:
            m.update(ng.encode("utf-8"))
        return m

    def _text_hash(self, text: str) -> str:
        """文本的 MD5 哈希（用于精确去重和 LSH key）。"""
        return hashlib.md5(text.encode("utf-8")).hexdigest()

    def deduplicate(self, records: List[Dict]) -> Tuple[List[Dict], List[Dict], Dict]:
        """
        对记录列表执行近似去重。

        算法：
        1. 精确去重：MD5 哈希去除完全相同的文本
        2. 近似去重：MinHash + LSH 去除高度相似的文本

        Returns:
            (保留列表, 去重列表, 统计信息)
        """
        logger = setup_logging()

        # 第一步：精确去重
        seen_hashes: Set[str] = set()
        exact_dedup_records = []
        exact_dup_count = 0

        for record in records:
            text = record.get("text", "")
            h = self._text_hash(text)
            if h not in seen_hashes:
                seen_hashes.add(h)
                exact_dedup_records.append(record)
            else:
                exact_dup_count += 1

        logger.info(f"  精确去重: 去除 {exact_dup_count} 条")

        # 第二步：MinHash 近似去重
        kept = []
        duplicates = []
        lsh = MinHashLSH(threshold=self.threshold, num_perm=self.num_perm)
        insert_count = 0

        for i, record in enumerate(tqdm(exact_dedup_records, desc="MinHash 近似去重")):
            text = record.get("text", "")
            if not text.strip():
                duplicates.append(record)
                continue

            mh = self._compute_minhash(text)
            key = f"doc_{i}"

            # 查询是否有相似文档
            result = lsh.query(mh)

            if not result:
                # 无相似文档，保留并插入索引
                try:
                    lsh.insert(key, mh)
                    insert_count += 1
                except ValueError:
                    pass  # key 冲突时跳过
                kept.append(record)
            else:
                record["discard_reason"] = f"near_duplicate_of:{result[0]}"
                duplicates.append(record)

        stats = {
            "input_count": len(records),
            "exact_dup": exact_dup_count,
            "near_dup": len(duplicates) - exact_dup_count,
            "kept": len(kept),
            "dedup_rate": 1 - len(kept) / max(len(records), 1),
        }

        return kept, duplicates, stats


def run_deduplication(config: Dict) -> Dict:
    """
    执行去重主流程（中英文分别处理）。

    Returns:
        {"zh": {...stats}, "en": {...stats}}
    """
    logger = setup_logging()
    paths = config["paths"]
    dedup_config = config["dedup"]

    all_stats = {}

    # for lang in ["zh", "en"]:
    for lang in ["en"]:
        logger.info(f"\n{'='*50}")
        logger.info(f"去重 [{lang}] 语料...")

        input_dir = os.path.join(paths["cleaned_dir"], lang)
        input_files = get_all_files(input_dir, ".jsonl")

        if not input_files:
            logger.warning(f"  未找到 {lang} 清洗文件: {input_dir}")
            all_stats[lang] = {"status": "no_input"}
            continue

        # 合并所有文件
        all_records = []
        for fp in input_files:
            all_records.extend(read_jsonl(fp))
        logger.info(f"  总文档数: {len(all_records)}")

        # 去重
        deduper = MinHashDeduplicator(
            num_perm=dedup_config.get("minhash_num_perm", 128),
            threshold=dedup_config.get("minhash_threshold", 0.8),
            ngram_size=dedup_config.get("minhash_ngram", 5),
        )

        kept, dups, stats = deduper.deduplicate(all_records)

        # 保存
        out_path = os.path.join(paths["deduped_dir"], lang, f"{lang}_deduped.jsonl")
        write_jsonl(kept, out_path)

        logger.info(f"  结果: kept={stats['kept']}, "
                    f"exact_dup={stats['exact_dup']}, "
                    f"near_dup={stats['near_dup']}, "
                    f"dedup_rate={stats['dedup_rate']:.2%}")

        all_stats[lang] = stats

    return all_stats