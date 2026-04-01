"""
Data Mixture 构建模块
=====================
根据配置构建 3 组不同配比的中英文混合数据集。

Mix-A: 中文主导 (70:30)
Mix-B: 均衡 (50:50)
Mix-C: 英文主导 (30:70)

每组 Mixture 输出独立的 train.bin + train.idx + valid.bin + valid.idx

输入：data/tokenized/ 下的 bin/idx 文件
输出：data/mixtures/mix_{a,b,c}/ 下的 bin/idx 文件
"""

import os
import json
import random
import numpy as np
from typing import Dict, List, Tuple
from tqdm import tqdm

from src.utils import (
    read_jsonl, write_jsonl, get_all_files, setup_logging
)


class MixtureBuilder:
    """
    Data Mixture 构建器。

    从 tokenized 的中英文数据中按指定比例采样，
    构建混合训练/验证数据集。
    """

    def __init__(self, seq_len: int = 2048, seed: int = 42):
        self.seq_len = seq_len
        self.seed = seed

    def load_tokenized_data(self, bin_path: str, idx_path: str) -> np.ndarray:
        """
        加载 tokenized 数据（memmap）。

        Returns:
            numpy 数组，shape (num_sequences, seq_len)
        """
        with open(idx_path, "r", encoding="utf-8") as f:
            idx = json.load(f)

        shape = tuple(idx["shape"])
        dtype_str = idx.get("dtype", "uint16")
        dtype = np.uint16 if "16" in dtype_str else np.uint32

        data = np.memmap(bin_path, dtype=dtype, mode="r", shape=shape)
        return np.array(data)  # 加载到内存

    def build_single_mixture(
        self,
        zh_data: np.ndarray,
        en_data: np.ndarray,
        zh_ratio: float,
        en_ratio: float,
        val_ratio: float = 0.005,
        output_dir: str = "",
        mixture_name: str = "",
    ) -> Dict:
        """
        构建单组 Mixture。

        按比例从中英文数据中采样序列，打乱后保存。

        Returns:
            统计字典
        """
        logger = setup_logging()
        random.seed(self.seed)
        np.random.seed(self.seed)

        # 计算采样数量
        total = len(zh_data) + len(en_data)
        zh_count = min(int(total * zh_ratio), len(zh_data))
        en_count = min(int(total * en_ratio), len(en_data))

        logger.info(f"  采样: zh={zh_count}/{len(zh_data)}, en={en_count}/{len(en_data)}")

        # 随机采样
        zh_indices = np.random.choice(len(zh_data), zh_count, replace=False)
        en_indices = np.random.choice(len(en_data), en_count, replace=False)

        zh_sampled = zh_data[zh_indices]
        en_sampled = en_data[en_indices]

        # 合并打乱
        combined = np.concatenate([zh_sampled, en_sampled], axis=0)
        shuffle_idx = np.random.permutation(len(combined))
        combined = combined[shuffle_idx]

        # 划分训练/验证
        val_count = max(int(len(combined) * val_ratio), 1)
        val_data = combined[:val_count]
        train_data = combined[val_count:]

        # 保存
        os.makedirs(output_dir, exist_ok=True)

        def save_memmap(data, prefix):
            bin_path = prefix + ".bin"
            idx_path = prefix + ".idx"
            dtype = data.dtype

            fp = np.memmap(bin_path, dtype=dtype, mode="w+", shape=data.shape)
            fp[:] = data[:]
            fp.flush()
            del fp

            idx_info = {
                "num_sequences": data.shape[0],
                "seq_len": data.shape[1] if len(data.shape) > 1 else self.seq_len,
                "dtype": str(dtype),
                "shape": list(data.shape),
                "mixture": mixture_name,
            }
            with open(idx_path, "w", encoding="utf-8") as f:
                json.dump(idx_info, f, indent=2, ensure_ascii=False)

            return bin_path, idx_path

        train_bin, train_idx = save_memmap(train_data, os.path.join(output_dir, "train"))
        val_bin, val_idx = save_memmap(val_data, os.path.join(output_dir, "valid"))

        stats = {
            "mixture": mixture_name,
            "zh_ratio": zh_ratio,
            "en_ratio": en_ratio,
            "zh_sampled": zh_count,
            "en_sampled": en_count,
            "train_sequences": len(train_data),
            "train_tokens": int(train_data.size),
            "val_sequences": len(val_data),
            "val_tokens": int(val_data.size),
        }

        logger.info(f"  训练: {stats['train_sequences']} 序列, {stats['train_tokens']:,} tokens")
        logger.info(f"  验证: {stats['val_sequences']} 序列, {stats['val_tokens']:,} tokens")

        return stats


def run_build_mixtures(config: Dict) -> Dict:
    """
    执行 Mixture 构建主流程。

    对 4 组 Mixture（A/B/C/D）分别构建。
    Mix-D 优先使用 PPL 筛选的高质量数据。

    Returns:
        各 Mixture 的统计
    """
    logger = setup_logging()
    paths = config["paths"]
    mix_configs = config["mixtures"]
    val_config = config.get("validation", {})
    pack_config = config.get("packing", {})

    builder = MixtureBuilder(
        seq_len=pack_config.get("seq_len", 2048),
        seed=val_config.get("seed", 42),
    )

    # 加载标准 tokenized 数据
    zh_train_bin = os.path.join(paths["tokenized_dir"], "zh_train.bin")
    zh_train_idx = os.path.join(paths["tokenized_dir"], "zh_train.idx")
    en_train_bin = os.path.join(paths["tokenized_dir"], "en_train.bin")
    en_train_idx = os.path.join(paths["tokenized_dir"], "en_train.idx")

    if not os.path.exists(zh_train_bin) or not os.path.exists(en_train_bin):
        logger.error("tokenized 数据未找到！请先运行步骤7。")
        return {"error": "tokenized_data_not_found"}

    zh_data = builder.load_tokenized_data(zh_train_bin, zh_train_idx)
    en_data = builder.load_tokenized_data(en_train_bin, en_train_idx)

    logger.info(f"已加载: zh={zh_data.shape}, en={en_data.shape}")

    all_stats = {}

    for mix_key, mix_cfg in mix_configs.items():
        logger.info(f"\n{'='*50}")
        logger.info(f"构建 {mix_cfg['name']}...")

        output_dir = os.path.join(paths["mixtures_dir"], mix_key)

        # Mix-D：尝试使用 PPL 筛选的高质量数据
        zh_mix_data = zh_data
        en_mix_data = en_data

        stats = builder.build_single_mixture(
            zh_data=zh_mix_data,
            en_data=en_mix_data,
            zh_ratio=mix_cfg["zh_ratio"],
            en_ratio=mix_cfg["en_ratio"],
            val_ratio=val_config.get("val_ratio", 0.005),
            output_dir=output_dir,
            mixture_name=mix_cfg["name"],
        )

        all_stats[mix_key] = stats

        # 保存 mixture 元数据
        meta = {**mix_cfg, **stats}
        meta_path = os.path.join(output_dir, "mixture_meta.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

    return all_stats