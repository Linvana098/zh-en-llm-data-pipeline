"""
Tokenize + Packing 模块
========================
将清洗后的文本用 SentencePiece 编码，并 pack 到固定长度序列中，
生成可直接用于预训练的 .bin + .idx 文件（numpy memmap 格式）。

Packing 策略：
- 将多个短文档拼接到 seq_len 长度
- 文档间用 <eos> token 分隔
- 记录每个 packed sequence 中的文档边界（document_ids）
- 减少 padding 浪费，提高训练效率

输入：data/decontaminated/{zh,en}/ + data/tokenizer/tokenizer.model
输出：data/tokenized/{lang}_train.bin, {lang}_train.idx 等
"""

import os
import json
import numpy as np
import sentencepiece as spm
from typing import Dict, List, Tuple
from tqdm import tqdm

from src.utils import read_jsonl, get_all_files, setup_logging


class TokenizerAndPacker:
    """
    Tokenize + Packing 处理器。

    将文本 tokenize 后 pack 到固定 seq_len 的 numpy memmap 文件中。
    """

    def __init__(self, model_path: str, seq_len: int = 2048, dtype: str = "uint16"):
        """
        Args:
            model_path: SentencePiece .model 文件路径
            seq_len: 每个 packed sequence 的长度
            dtype: token id 存储类型（vocab < 65535 用 uint16，否则 uint32）
        """
        self.sp = spm.SentencePieceProcessor()
        self.sp.Load(model_path)
        self.seq_len = seq_len
        self.dtype = np.uint16 if dtype == "uint16" else np.uint32

        # 特殊 token id
        self.eos_id = self.sp.eos_id()
        self.bos_id = self.sp.bos_id()
        self.pad_id = self.sp.pad_id()
        self.unk_id = self.sp.unk_id()

    def tokenize_texts(self, texts: List[str]) -> List[List[int]]:
        """
        批量 tokenize 文本。

        每条文本末尾自动添加 <eos>。

        Returns:
            token id 列表的列表
        """
        all_ids = []
        for text in tqdm(texts, desc="Tokenize"):
            ids = self.sp.Encode(text, out_type=int)
            ids.append(self.eos_id)  # 文档结尾加 <eos>
            all_ids.append(ids)
        return all_ids

    def pack_sequences(
        self, all_ids: List[List[int]]
    ) -> Tuple[np.ndarray, List[Dict]]:
        """
        将 tokenized 文本 pack 到固定 seq_len 中。

        策略：
        - 将短文档拼接成 seq_len 长度的序列
        - 超过 seq_len 的文档按 seq_len 截断
        - 记录每个 packed sequence 的文档边界

        Returns:
            (packed_data: np.ndarray, index_info: List[Dict])
            packed_data shape: (num_sequences, seq_len)
        """
        logger = setup_logging()

        packed = []
        index_info = []
        buffer = []
        doc_boundaries = []  # 当前 buffer 中的文档边界

        # 把-1替换为unk
        all_ids = [[t if t != -1 else self.unk_id for t in ids] for ids in all_ids]
        total_tokens = sum(len(ids) for ids in all_ids)
        logger.info(f"  总 token 数: {total_tokens:,}")

        for doc_idx, ids in enumerate(all_ids):
            buffer.extend(ids)
            doc_boundaries.append(len(buffer))

            # 当 buffer 足够长时，切出 packed sequence
            while len(buffer) >= self.seq_len:
                seq = buffer[:self.seq_len]
                packed.append(seq)

                # 记录索引信息
                info = {
                    "seq_idx": len(packed) - 1,
                    "tokens": self.seq_len,
                }
                index_info.append(info)

                buffer = buffer[self.seq_len:]
                doc_boundaries = [max(0, b - self.seq_len) for b in doc_boundaries if b > self.seq_len]

        # # 处理剩余 buffer（丢弃不足 seq_len 的尾部，或 pad）
        # if len(buffer) > self.seq_len // 2:  # 超过一半则 pad
        #     seq = buffer + [self.pad_id] * (self.seq_len - len(buffer))
        #     packed.append(seq[:self.seq_len])
        #     index_info.append({
        #         "seq_idx": len(packed) - 1,
        #         "tokens": len(buffer),
        #         "padded": True,
        #     })

        data = np.array(packed, dtype=self.dtype)
        logger.info(f"  Packed 序列数: {len(packed)}, shape: {data.shape}")
        logger.info(f"  有效 token 占比: {total_tokens / max(data.size, 1):.2%}")

        return data, index_info

    def save(
        self,
        data: np.ndarray,
        index_info: List[Dict],
        output_prefix: str
    ) -> Tuple[str, str]:
        """
        保存 packed 数据为 .bin（memmap）和 .idx（JSON）文件。

        Args:
            data: packed numpy 数组
            index_info: 索引信息列表
            output_prefix: 输出前缀（如 "data/tokenized/zh_train"）

        Returns:
            (bin_path, idx_path)
        """
        os.makedirs(os.path.dirname(output_prefix), exist_ok=True)

        bin_path = output_prefix + ".bin"
        idx_path = output_prefix + ".idx"

        # 保存 .bin（numpy memmap 格式，支持懒加载）
        fp = np.memmap(bin_path, dtype=self.dtype, mode="w+", shape=data.shape)
        fp[:] = data[:]
        fp.flush()
        del fp

        # 保存 .idx（JSON 索引）
        idx = {
            "num_sequences": data.shape[0],
            "seq_len": data.shape[1] if len(data.shape) > 1 else self.seq_len,
            "dtype": str(self.dtype),
            "shape": list(data.shape),
            "sequences": index_info,
        }
        with open(idx_path, "w", encoding="utf-8") as f:
            json.dump(idx, f, indent=2, ensure_ascii=False)

        return bin_path, idx_path


def run_tokenize_and_pack(config: Dict) -> Dict:
    """
    执行 Tokenize + Packing 主流程。

    对中英文分别 tokenize 并 pack，输出训练和验证数据。

    Returns:
        统计信息字典
    """
    logger = setup_logging()
    paths = config["paths"]
    pack_config = config["packing"]
    val_config = config.get("validation", {})

    model_path = os.path.join(paths["tokenizer_dir"], "tokenizer.model")
    if not os.path.exists(model_path):
        logger.error(f"Tokenizer 模型未找到: {model_path}")
        logger.error("请先运行步骤6: python scripts/06_train_tokenizer.py")
        return {"error": "tokenizer_not_found"}

    packer = TokenizerAndPacker(
        model_path=model_path,
        seq_len=pack_config.get("seq_len", 2048),
        dtype=pack_config.get("dtype", "uint16"),
    )

    stats = {}
    for lang in ["zh", "en"]:
        logger.info(f"\n{'='*50}")
        logger.info(f"Tokenize + Pack [{lang}]")

        input_dir = os.path.join(paths["decontaminated_dir"], lang)
        input_files = get_all_files(input_dir, ".jsonl")

        if not input_files:
            logger.warning(f"  未找到文件: {input_dir}")
            stats[lang] = {"status": "no_input"}
            continue

        # 读取所有文本
        all_texts = []
        for fp in input_files:
            for r in read_jsonl(fp):
                text = r.get("text", "").strip()
                if text:
                    all_texts.append(text)

        logger.info(f"  文档数: {len(all_texts)}")

        # 划分训练/验证集
        val_ratio = val_config.get("val_ratio", 0.02)
        seed = val_config.get("seed", 42)
        import random
        random.seed(seed)
        random.shuffle(all_texts)

        val_count = max(int(len(all_texts) * val_ratio), 1)
        val_texts = all_texts[:val_count]
        train_texts = all_texts[val_count:]

        logger.info(f"  训练: {len(train_texts)}, 验证: {len(val_texts)}")

        # Tokenize + Pack 训练集
        train_ids = packer.tokenize_texts(train_texts)
        train_data, train_idx = packer.pack_sequences(train_ids)
        train_prefix = os.path.join(paths["tokenized_dir"], f"{lang}_train")
        packer.save(train_data, train_idx, train_prefix)

        # Tokenize + Pack 验证集
        val_ids = packer.tokenize_texts(val_texts)
        val_data, val_idx = packer.pack_sequences(val_ids)
        val_prefix = os.path.join(paths["tokenized_dir"], f"{lang}_valid")
        packer.save(val_data, val_idx, val_prefix)

        stats[lang] = {
            "train_docs": len(train_texts),
            "train_sequences": train_data.shape[0],
            "train_total_tokens": int(train_data.size),
            "val_docs": len(val_texts),
            "val_sequences": val_data.shape[0],
            "val_total_tokens": int(val_data.size),
        }

        logger.info(f"  训练: {stats[lang]['train_sequences']} 序列, "
                    f"{stats[lang]['train_total_tokens']:,} tokens")
        logger.info(f"  验证: {stats[lang]['val_sequences']} 序列, "
                    f"{stats[lang]['val_total_tokens']:,} tokens")

    return stats