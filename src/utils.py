"""
通用工具模块
============
提供配置加载、目录创建、文件读写、日志系统等基础功能。
所有其他模块均依赖此模块，确保耦合正确。
"""

import os
import json
import yaml
import glob
import logging
from typing import List, Dict, Any, Iterator, Optional


def setup_logging(
    log_file: Optional[str] = None,
    level: int = logging.INFO
) -> logging.Logger:
    """
    配置全局日志（支持控制台+文件双输出）。

    Args:
        log_file: 日志文件路径（可选，为 None 则仅控制台输出）
        level: 日志级别

    Returns:
        配置好的 Logger 实例
    """
    logger = logging.getLogger("pretrain_data_engine")

    # 避免重复添加 handler
    if logger.handlers:
        return logger

    logger.setLevel(level)
    formatter = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # 控制台输出
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # 文件输出（可选）
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def load_config(config_path: str = "configs/data_config.yaml") -> Dict[str, Any]:
    """
    加载 YAML 配置文件。

    Args:
        config_path: 配置文件路径（相对于项目根目录）

    Returns:
        配置字典
    """
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config


def ensure_dirs(config: Dict[str, Any]) -> None:
    """
    根据配置创建所有必要目录（含所有子目录）。

    自动创建：
    - raw/chinese, raw/english
    - detected/zh, detected/en
    - cleaned/zh, cleaned/en
    - deduped/zh, deduped/en
    - ppl_scored/zh, ppl_scored/en, ppl_scored/zh/high_quality, ...
    - decontaminated/zh, decontaminated/en
    - tokenizer, tokenized, benchmarks, reports
    - mixtures/mix_a, mix_b, mix_c, mix_d

    Args:
        config: 全局配置字典
    """
    paths = config["paths"]

    # 基础目录
    base_dirs = [
        paths.get("raw_dir", "data/raw"),
        os.path.join(paths.get("raw_dir", "data/raw"), "chinese"),
        os.path.join(paths.get("raw_dir", "data/raw"), "english"),
        paths.get("detected_dir", "data/detected"),
        os.path.join(paths.get("detected_dir", "data/detected"), "zh"),
        os.path.join(paths.get("detected_dir", "data/detected"), "en"),
        paths.get("cleaned_dir", "data/cleaned"),
        os.path.join(paths.get("cleaned_dir", "data/cleaned"), "zh"),
        os.path.join(paths.get("cleaned_dir", "data/cleaned"), "en"),
        paths.get("deduped_dir", "data/deduped"),
        os.path.join(paths.get("deduped_dir", "data/deduped"), "zh"),
        os.path.join(paths.get("deduped_dir", "data/deduped"), "en"),
        paths.get("ppl_scored_dir", "data/ppl_scored"),
        os.path.join(paths.get("ppl_scored_dir", "data/ppl_scored"), "zh"),
        os.path.join(paths.get("ppl_scored_dir", "data/ppl_scored"), "en"),
        os.path.join(paths.get("ppl_scored_dir", "data/ppl_scored"), "zh", "high_quality"),
        os.path.join(paths.get("ppl_scored_dir", "data/ppl_scored"), "en", "high_quality"),
        paths.get("decontaminated_dir", "data/decontaminated"),
        os.path.join(paths.get("decontaminated_dir", "data/decontaminated"), "zh"),
        os.path.join(paths.get("decontaminated_dir", "data/decontaminated"), "en"),
        paths.get("tokenizer_dir", "data/tokenizer"),
        paths.get("tokenized_dir", "data/tokenized"),
        paths.get("benchmarks_dir", "data/benchmarks"),
        paths.get("reports_dir", "reports"),
    ]

    for d in base_dirs:
        os.makedirs(d, exist_ok=True)

    # Mixture 子目录
    mixtures_dir = paths.get("mixtures_dir", "data/mixtures")
    for mix_name in config.get("mixtures", {}).keys():
        os.makedirs(os.path.join(mixtures_dir, mix_name), exist_ok=True)


def read_jsonl(file_path: str) -> List[Dict]:
    """
    读取 JSONL 文件（每行一个 JSON 对象）。

    格式示例：{"text": "这是一段文本", "source": "wiki", ...}

    Args:
        file_path: JSONL 文件路径

    Returns:
        字典列表
    """
    data = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    data.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return data


def write_jsonl(data: List[Dict], file_path: str) -> None:
    """
    写入 JSONL 文件。

    Args:
        data: 字典列表
        file_path: 输出文件路径（目录不存在会自动创建）
    """
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def iter_jsonl(file_path: str) -> Iterator[Dict]:
    """
    迭代读取 JSONL 文件（内存友好，适合大文件）。

    Args:
        file_path: JSONL 文件路径

    Yields:
        单条记录字典
    """
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def get_all_files(directory: str, extension: str = ".jsonl") -> List[str]:
    """
    获取目录下所有指定扩展名的文件（递归）。

    Args:
        directory: 目录路径
        extension: 文件扩展名（如 ".jsonl"）

    Returns:
        文件路径列表（已排序）
    """
    if not os.path.exists(directory):
        return []
    pattern = os.path.join(directory, f"**/*{extension}")
    return sorted(glob.glob(pattern, recursive=True))


def count_lines(file_path: str) -> int:
    """统计文件行数。"""
    count = 0
    with open(file_path, "r", encoding="utf-8") as f:
        for _ in f:
            count += 1
    return count


def count_tokens_in_text(text: str) -> int:
    """粗略统计文本中的 token 数（按空格分词，中文按字符）。"""
    count = 0
    for char in text:
        if '\u4e00' <= char <= '\u9fff':
            count += 1  # 中文字符计为1个token
        elif char == ' ':
            count += 1  # 空格分割英文word
    return max(count, len(text.split()))