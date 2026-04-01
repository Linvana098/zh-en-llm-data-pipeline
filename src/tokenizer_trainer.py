"""
SentencePiece Tokenizer 训练模块
=================================
训练中英文联合 BPE/Unigram Tokenizer，生成 .model + .vocab 文件。

特性：
- 支持中英文混合训练
- 支持 byte_fallback（处理 OOV）
- 自定义特殊 token：<bos>, <eos>, <pad>, <unk>
- 自动按比例采样中英文语料
- 训练后自动评估压缩率

输入：data/decontaminated/{zh,en}/
输出：data/tokenizer/tokenizer.model, tokenizer.vocab
"""

import os
import random
import sentencepiece as spm
from typing import Dict, List
from tqdm import tqdm

from src.utils import read_jsonl, get_all_files, setup_logging


class TokenizerTrainer:
    """SentencePiece Tokenizer 训练器。"""

    def __init__(self, config: Dict):
        """
        Args:
            config: tokenizer 配置字典
        """
        self.model_type = config.get("model_type", "bpe")
        self.vocab_size = config.get("vocab_size", 32000)
        self.character_coverage = config.get("character_coverage", 0.9999)
        self.byte_fallback = config.get("byte_fallback", True)
        self.max_sentence_length = config.get("max_sentence_length", 16384)
        self.num_threads = config.get("num_threads", 8)
        self.train_sample_size = config.get("train_sample_size", 5000000)
        self.special_tokens = config.get("special_tokens", [
            "<bos>", "<eos>", "<pad>", "<unk>"
        ])

    def prepare_training_corpus(
        self,
        zh_dir: str,
        en_dir: str,
        output_path: str,
        seed: int = 42
    ) -> str:
        """
        准备 tokenizer 训练语料：按比例采样中英文文本。

        Args:
            zh_dir: 中文语料目录
            en_dir: 英文语料目录
            output_path: 输出的训练语料文件路径（纯文本，每行一个句子/段落）
            seed: 随机种子

        Returns:
            训练语料文件路径
        """
        logger = setup_logging()
        random.seed(seed)

        # 读取中文文本
        zh_texts = []
        for fp in get_all_files(zh_dir, ".jsonl"):
            for r in read_jsonl(fp):
                text = r.get("text", "").strip()
                if text:
                    zh_texts.append(text)

        # 读取英文文本
        en_texts = []
        for fp in get_all_files(en_dir, ".jsonl"):
            for r in read_jsonl(fp):
                text = r.get("text", "").strip()
                if text:
                    en_texts.append(text)

        logger.info(f"中文文本: {len(zh_texts)} 条, 英文文本: {len(en_texts)} 条")

        # 合并打乱
        all_texts = zh_texts + en_texts
        random.shuffle(all_texts)

        # 写入训练语料（按段落拆行）
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        line_count = 0
        with open(output_path, "w", encoding="utf-8") as f:
            for text in all_texts:
                # 按段落分行（SentencePiece 期望每行一个句子/段落）
                paragraphs = text.split("\n")
                for para in paragraphs:
                    para = para.strip()
                    if para and len(para) >= 10:
                        f.write(para + "\n")
                        line_count += 1

        logger.info(f"训练语料: zh={len(zh_texts)}, en={len(en_texts)}, "
                    f"总行数={line_count} → {output_path}")
        return output_path

    def train(self, corpus_path: str, output_dir: str) -> str:
        """
        训练 SentencePiece Tokenizer。

        Args:
            corpus_path: 训练语料路径（纯文本）
            output_dir: 输出目录

        Returns:
            模型文件路径
        """
        logger = setup_logging()
        os.makedirs(output_dir, exist_ok=True)

        model_prefix = os.path.join(output_dir, "tokenizer")

        # 构建特殊 token 参数
        user_defined_symbols = [t for t in self.special_tokens if t != "<unk>"]

        logger.info(f"开始训练 SentencePiece {self.model_type.upper()} Tokenizer...")
        logger.info(f"  vocab_size: {self.vocab_size}")
        logger.info(f"  model_type: {self.model_type}")
        logger.info(f"  character_coverage: {self.character_coverage}")
        logger.info(f"  byte_fallback: {self.byte_fallback}")

        spm.SentencePieceTrainer.Train(
            input=corpus_path,
            model_prefix=model_prefix,
            model_type=self.model_type,
            vocab_size=self.vocab_size,
            character_coverage=self.character_coverage,
            byte_fallback=self.byte_fallback,
            max_sentence_length=self.max_sentence_length,
            num_threads=self.num_threads,
            user_defined_symbols=user_defined_symbols,
            unk_id=3,          # <unk> = 3
            bos_id=0,          # <bos> = 0
            eos_id=1,          # <eos> = 1
            pad_id=2,          # <pad> = 2
            train_extremely_large_corpus=False,
            shuffle_input_sentence=True,
        )

        model_path = model_prefix + ".model"
        vocab_path = model_prefix + ".vocab"

        logger.info(f"训练完成！")
        logger.info(f"  模型: {model_path}")
        logger.info(f"  词表: {vocab_path}")

        return model_path

    @staticmethod
    def evaluate(model_path: str, test_texts: Dict[str, List[str]]) -> Dict:
        """
        评估 Tokenizer 压缩率。

        Args:
            model_path: .model 文件路径
            test_texts: {"zh": [...], "en": [...]}

        Returns:
            评估指标字典
        """
        logger = setup_logging()
        sp = spm.SentencePieceProcessor()
        sp.Load(model_path)

        results = {"vocab_size": sp.GetPieceSize()}

        for lang, texts in test_texts.items():
            if not texts:
                continue

            total_chars = 0
            total_tokens = 0
            total_words = 0

            for text in texts[:1000]:  # 取前 1000 条评估
                tokens = sp.Encode(text, out_type=str)
                total_tokens += len(tokens)
                total_chars += len(text)
                total_words += len(text.split())

            results[lang] = {
                "sample_count": min(len(texts), 1000),
                "total_chars": total_chars,
                "total_tokens": total_tokens,
                "tokens_per_char": round(total_tokens / max(total_chars, 1), 4),
                "tokens_per_word": round(total_tokens / max(total_words, 1), 4),
                "chars_per_token": round(total_chars / max(total_tokens, 1), 4),
            }

            logger.info(f"  [{lang}] tokens/char={results[lang]['tokens_per_char']:.4f}, "
                        f"chars/token={results[lang]['chars_per_token']:.4f}")

        return results


def run_tokenizer_training(config: Dict) -> Dict:
    """
    执行 Tokenizer 训练主流程。

    Returns:
        {"model_path": str, "evaluation": {...}}
    """
    logger = setup_logging()
    paths = config["paths"]
    tok_config = config["tokenizer"]

    trainer = TokenizerTrainer(tok_config)

    # 准备训练语料
    corpus_path = os.path.join(paths["tokenizer_dir"], "train_corpus.txt")
    trainer.prepare_training_corpus(
        zh_dir=os.path.join(paths["decontaminated_dir"], "zh"),
        en_dir=os.path.join(paths["decontaminated_dir"], "en"),
        output_path=corpus_path,
        seed=config.get("validation", {}).get("seed", 42),
    )

    # 训练
    model_path = trainer.train(corpus_path, paths["tokenizer_dir"])

    # 评估
    zh_texts = []
    for fp in get_all_files(os.path.join(paths["decontaminated_dir"], "zh"), ".jsonl"):
        for r in read_jsonl(fp):
            zh_texts.append(r.get("text", ""))
    en_texts = []
    for fp in get_all_files(os.path.join(paths["decontaminated_dir"], "en"), ".jsonl"):
        for r in read_jsonl(fp):
            en_texts.append(r.get("text", ""))

    evaluation = TokenizerTrainer.evaluate(
        model_path, {"zh": zh_texts, "en": en_texts}
    )

    logger.info(f"\nTokenizer 评估结果:")
    for k, v in evaluation.items():
        logger.info(f"  {k}: {v}")

    return {"model_path": model_path, "evaluation": evaluation}