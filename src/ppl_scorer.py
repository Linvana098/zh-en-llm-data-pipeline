"""
困惑度（PPL）质量打分模块
==========================
使用预训练语言模型对文本计算困惑度（Perplexity），作为数据质量量化指标。

- 中文：uer/gpt2-chinese-cluecorpussmall（轻量 GPT-2，约 300MB）
- 英文：gpt2（标准 GPT-2 small，约 500MB）
- 支持滑动窗口处理长文本

用途：
1. 数据质量可视化报告（PPL 分布直方图）
2. Mix-D（质量优先）的科学筛选依据
3. 替代主观规则打分，提供量化指标

注意：
- 首次运行会自动下载模型，需网络连接
- 可在 config 中设置 ppl_scorer.enabled: false 跳过
"""

import os
import math
import numpy as np
import torch
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm

from src.utils import read_jsonl, write_jsonl, get_all_files, setup_logging


class PPLScorer:
    """
    基于 GPT-2 的困惑度打分器。

    对每条文本计算 PPL：
    - PPL 越低 → 文本越"流畅"（但极低可能是模板/重复）
    - PPL 越高 → 文本越"异常"（可能是乱码/低质量）
    - 合理范围通常在 10~1500 之间
    """

    def __init__(
        self,
        model_name: str,
        device: str = "auto",
        max_length: int = 512,
        stride: int = 256
    ):
        """
        Args:
            model_name: HuggingFace 模型名称
            device: "auto"/"cuda"/"cpu"
            max_length: 模型最大输入长度
            stride: 滑动窗口步长（处理超长文本）
        """
        self.logger = setup_logging()
        self.model_name = model_name
        self.max_length = max_length
        self.stride = stride

        # 延迟导入（避免无 GPU 时报错）
        from transformers import AutoModelForCausalLM, AutoTokenizer

        # 设备选择
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.logger.info(f"加载 PPL 模型: {model_name} → {self.device}")

        # 加载模型
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16)
        self.model.to(self.device)
        self.model.eval()

        # GPT-2 默认无 pad token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        param_count = sum(p.numel() for p in self.model.parameters()) / 1e6
        self.logger.info(f"模型加载完成: {param_count:.1f}M 参数")

    @torch.no_grad()
    def compute_ppl(self, text: str) -> float:
        """
        计算单条文本的困惑度。

        对于短文本（≤ max_length）：直接前向传播
        对于长文本（> max_length）：滑动窗口分段计算

        Args:
            text: 输入文本

        Returns:
            PPL 值（float），失败返回 -1.0
        """
        try:
            text = text.strip()
            if not text:
                return -1.0

            encodings = self.tokenizer(
                text,
                return_tensors="pt",
                truncation=False,
                add_special_tokens=True
            )
            input_ids = encodings["input_ids"]
            seq_len = input_ids.size(1)

            if seq_len < 4:
                return -1.0

            # 短文本：直接计算
            if seq_len <= self.max_length:
                input_ids = input_ids.to(self.device)
                outputs = self.model(input_ids, labels=input_ids)
                return min(math.exp(outputs.loss.item()), 1e6)

            # 长文本：滑动窗口
            nlls = []
            prev_end = 0

            for begin in range(0, seq_len, self.stride):
                end = min(begin + self.max_length, seq_len)
                target_len = end - prev_end

                chunk = input_ids[:, begin:end].to(self.device)
                target = chunk.clone()
                target[:, :-target_len] = -100

                outputs = self.model(chunk, labels=target)
                nlls.append(outputs.loss.item() * target_len)
                prev_end = end

                if end == seq_len:
                    break

            total_nll = sum(nlls)
            total_tokens = seq_len - 1
            return min(math.exp(total_nll / max(total_tokens, 1)), 1e6)

        except Exception as e:
            return -1.0

    def score_batch(self, texts: List[str]) -> List[float]:
        """
        批量打分（逐条处理避免 OOM）。

        Returns:
            PPL 列表
        """
        return [
            round(self.compute_ppl(t), 2)
            for t in tqdm(texts, desc=f"PPL [{self.model_name}]")
        ]

    @staticmethod
    def analyze_distribution(ppls: List[float]) -> Dict:
        """
        分析 PPL 分布统计。

        Returns:
            包含 count, mean, median, std, percentiles, distribution 的字典
        """
        valid = [p for p in ppls if p > 0]
        if not valid:
            return {"count": 0, "invalid_count": len(ppls)}

        arr = np.array(valid)
        stats = {
            "count": len(valid),
            "invalid_count": len(ppls) - len(valid),
            "mean": round(float(np.mean(arr)), 2),
            "median": round(float(np.median(arr)), 2),
            "std": round(float(np.std(arr)), 2),
            "min": round(float(np.min(arr)), 2),
            "max": round(float(np.max(arr)), 2),
            "p5": round(float(np.percentile(arr, 5)), 2),
            "p25": round(float(np.percentile(arr, 25)), 2),
            "p75": round(float(np.percentile(arr, 75)), 2),
            "p95": round(float(np.percentile(arr, 95)), 2),
        }

        # 分段统计
        bins = [0, 50, 100, 200, 500, 1000, 5000, float("inf")]
        labels = ["<50", "50-100", "100-200", "200-500", "500-1k", "1k-5k", ">5k"]
        hist, _ = np.histogram(arr, bins=bins)
        stats["distribution"] = {l: int(c) for l, c in zip(labels, hist)}

        return stats


class PPLQualityFilter:
    """
    基于 PPL 的质量过滤器。

    将文本分三类：
    - 高质量：low ≤ PPL ≤ high
    - 低PPL可疑：PPL < low（模板/重复）
    - 高PPL低质：PPL > high（乱码/噪音）
    """

    def __init__(self, low_threshold: float = 10.0, high_threshold: float = 1500.0):
        self.low = low_threshold
        self.high = high_threshold

    def filter(self, records: List[Dict]) -> Tuple[List[Dict], List[Dict], List[Dict]]:
        """
        Returns:
            (高质量, 低PPL可疑, 高PPL低质)
        """
        good, too_low, too_high = [], [], []
        for r in records:
            ppl = r.get("ppl", -1)
            if ppl <= 0:
                good.append(r)  # 无法计算的保守保留
            elif ppl < self.low:
                too_low.append(r)
            elif ppl > self.high:
                too_high.append(r)
            else:
                good.append(r)
        return good, too_low, too_high


def run_ppl_scoring(config: Dict) -> Dict:
    """
    执行 PPL 打分主流程。

    步骤：
    1. 加载中/英文 GPT-2 模型
    2. 读取 deduped 数据
    3. 逐条计算 PPL
    4. 保存带 ppl 字段的全量数据
    5. 保存 PPL 筛选的高质量子集（用于 Mix-D）
    6. 返回统计

    Returns:
        {"zh": {...}, "en": {...}}
    """
    logger = setup_logging()
    paths = config["paths"]
    ppl_config = config.get("ppl_scorer", {})

    if not ppl_config.get("enabled", True):
        logger.info("PPL 打分已禁用（config.ppl_scorer.enabled=false），跳过。")
        return {"status": "disabled"}

    stats = {}
    models = {
        "zh": ppl_config.get("zh_model", "uer/gpt2-chinese-cluecorpussmall"),
        "en": ppl_config.get("en_model", "openai-community/gpt2"),
    }

    for lang in ["zh", "en"]:
        logger.info(f"\n{'='*50}")
        logger.info(f"PPL 打分 [{lang}] | 模型: {models[lang]}")

        # 加载模型
        try:
            scorer = PPLScorer(
                model_name=models[lang],
                device=ppl_config.get("device", "auto"),
                max_length=ppl_config.get("max_length", 512),
                stride=ppl_config.get("stride", 256),
            )
        except Exception as e:
            logger.error(f"模型加载失败: {e}")
            logger.error("请确保已安装 transformers 并可访问 HuggingFace。")
            stats[lang] = {"status": "failed", "error": str(e)}
            continue

        # 读取数据
        input_dir = os.path.join(paths["deduped_dir"], lang)
        input_files = get_all_files(input_dir, ".jsonl")
        if not input_files:
            logger.warning(f"  未找到去重文件: {input_dir}")
            stats[lang] = {"status": "no_input"}
            continue

        all_records = []
        for fp in input_files:
            all_records.extend(read_jsonl(fp))
        if lang == 'zh':
            all_records = all_records[:300000]
        else:
            all_records = all_records[:250000]
        logger.info(f"  总文档数: {len(all_records)}")

        # 打分
        texts = [r.get("text", "") for r in all_records]
        ppls = scorer.score_batch(texts)

        # 写入 ppl 字段
        for record, ppl in zip(all_records, ppls):
            record["ppl"] = ppl

        # 保存全量
        scored_dir = os.path.join(paths["ppl_scored_dir"], lang)
        out_path = os.path.join(scored_dir, f"{lang}_ppl_scored.jsonl")
        write_jsonl(all_records, out_path)
        logger.info(f"  全量保存: {out_path}")

        # 分布统计
        dist = PPLScorer.analyze_distribution(ppls)
        logger.info(f"  PPL 分布: {dist}")

        # 高质量筛选
        if lang == "zh":
            filterer = PPLQualityFilter(
                    low_threshold=ppl_config.get("zh_low_threshold", 10.0),
                    high_threshold=ppl_config.get("zh_high_threshold", 400.0),
                )
            good, too_low, too_high = filterer.filter(all_records)
        else:
            filterer = PPLQualityFilter(
                    low_threshold=ppl_config.get("en_low_threshold", 10.0),
                    high_threshold=ppl_config.get("en_high_threshold", 150.0),
                )
            good, too_low, too_high = filterer.filter(all_records)

        hq_dir = os.path.join(scored_dir, "high_quality")
        os.makedirs(hq_dir, exist_ok=True)
        hq_path = os.path.join(hq_dir, f"{lang}_high_quality.jsonl")
        write_jsonl(good, hq_path)
        logger.info(f"  高质量: {len(good)} 条 → {hq_path}")
        logger.info(f"  低PPL可疑: {len(too_low)}, 高PPL低质: {len(too_high)}")

        stats[lang] = {
            "total": len(all_records),
            "good": len(good),
            "too_low_ppl": len(too_low),
            "too_high_ppl": len(too_high),
            "distribution": dist,
        }

        # 释放显存
        del scorer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return stats