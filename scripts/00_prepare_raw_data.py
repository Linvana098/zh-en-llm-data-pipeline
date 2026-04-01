"""
步骤0：原始语料格式整理
========================
将从各处下载的不同格式语料，统一转换为项目标准 JSONL 格式。

支持的输入格式：
- .jsonl / .jsonl.gz / .jsonl.zst  (JSON Lines)
- .json / .json.gz                  (单个 JSON 数组/对象)
- .parquet                          (Apache Parquet)
- .txt / .txt.gz                    (纯文本，每个文件一篇文档)
- .csv / .csv.gz / .tsv             (表格数据)

输出：data/raw/chinese/*.jsonl 和 data/raw/english/*.jsonl

使用方法：
  1. 将下载的语料放入 data/downloads/ 目录，按来源分子目录：
     data/downloads/
     ├── zhwiki/              # 中文维基
     │   └── zhwiki_articles.jsonl.gz
     ├── thucnews/            # THUCNews
     │   └── *.txt
     ├── c4_en/               # C4 英文
     │   ├── c4-train.00000-of-01024.json.gz
     │   └── ...
     ├── pile/                # The Pile
     │   └── *.jsonl.zst
     ├── skywork/             # SkyPile
     │   └── *.parquet
     ├── wudao/               # WuDaoCorpora
     │   └── *.json.gz
     └── mmlu/                # Benchmark
         ├── test/
         │   └── *.csv
         └── ...

  2. 编辑本脚本底部的 SOURCE_CONFIG，指定每个来源的：
     - 路径、语言、格式、文本字段名
  3. 运行: python scripts/00_prepare_raw_data.py
"""

import os
import sys
import json
import gzip
import csv
import glob
import hashlib
from typing import Dict, List, Iterator, Optional
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

from src.utils import load_config, ensure_dirs, setup_logging


# ============================================================
# 格式读取器：每种格式一个 generator，统一 yield dict
# ============================================================

def read_jsonl_file(file_path: str, text_field: str = "text") -> Iterator[Dict]:
    """
    读取 .jsonl 文件（支持 .gz 和 .zst 压缩）。

    Args:
        file_path: 文件路径
        text_field: JSON 中文本字段名（不同数据集可能不同，
                    如 "text", "content", "passage", "raw_content" 等）
    """
    open_func = open
    mode = "r"

    if file_path.endswith(".gz"):
        open_func = gzip.open
        mode = "rt"
    elif file_path.endswith(".zst"):
        try:
            import zstandard as zstd
        except ImportError:
            raise ImportError("需要安装 zstandard: pip install zstandard")
        # zstd 需要特殊处理
        dctx = zstd.ZstdDecompressor()
        with open(file_path, "rb") as fh:
            reader = dctx.stream_reader(fh)
            import io
            text_stream = io.TextIOWrapper(reader, encoding="utf-8")
            for line_num, line in enumerate(text_stream):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    text = _extract_text(obj, text_field)
                    if text:
                        yield obj if text_field == "text" and "text" in obj else {"text": text,
                                                                                  **{k: v for k, v in obj.items() if
                                                                                     k != text_field}}
                except json.JSONDecodeError:
                    continue
        return  # zst 已在内部处理完

    with open_func(file_path, mode, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                text = _extract_text(obj, text_field)
                if text:
                    if text_field != "text":
                        obj["text"] = text
                    yield obj
            except json.JSONDecodeError:
                continue


def read_json_file(file_path: str, text_field: str = "text") -> Iterator[Dict]:
    """
    读取 .json 文件（整个文件是一个 JSON 数组或对象）。
    支持 .json.gz 压缩。

    常见情况：
    - 文件是 JSON 数组 [{"text": "..."}, ...]
    - 文件是嵌套结构 {"data": [{"text": "..."}, ...]}
    """
    open_func = open
    mode = "r"
    if file_path.endswith(".gz"):
        open_func = gzip.open
        mode = "rt"

    with open_func(file_path, mode, encoding="utf-8") as f:
        content = f.read()

    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        # 可能是多个 JSON 对象拼接（实际上是 JSONL）
        for line in content.strip().split("\n"):
            line = line.strip()
            if line:
                try:
                    obj = json.loads(line)
                    text = _extract_text(obj, text_field)
                    if text:
                        yield {"text": text, "source": obj.get("source", "")}
                except json.JSONDecodeError:
                    continue
        return

    # 如果是数组
    if isinstance(data, list):
        for obj in data:
            if isinstance(obj, dict):
                text = _extract_text(obj, text_field)
                if text:
                    yield {"text": text, **{k: v for k, v in obj.items() if k != text_field and k != "text"}}
            elif isinstance(obj, str):
                # 直接是字符串数组
                if obj.strip():
                    yield {"text": obj.strip()}

    # 如果是对象，尝试找数组字段
    elif isinstance(data, dict):
        # 常见嵌套：{"data": [...]} 或 {"rows": [...]} 或 {"articles": [...]}
        for key in ["data", "rows", "articles", "documents", "texts", "samples"]:
            if key in data and isinstance(data[key], list):
                for obj in data[key]:
                    if isinstance(obj, dict):
                        text = _extract_text(obj, text_field)
                        if text:
                            yield {"text": text}
                    elif isinstance(obj, str) and obj.strip():
                        yield {"text": obj.strip()}
                return

        # 单个文档
        text = _extract_text(data, text_field)
        if text:
            yield {"text": text}


def read_parquet_file(file_path: str, text_field: str = "text") -> Iterator[Dict]:
    """
    读取 .parquet 文件。

    很多 HuggingFace 数据集以 parquet 分片存储。
    """
    try:
        import pyarrow.parquet as pq
    except ImportError:
        try:
            import pandas as pd
            df = pd.read_parquet(file_path)
            for _, row in df.iterrows():
                row_dict = row.to_dict()
                text = _extract_text(row_dict, text_field)
                if text:
                    yield {"text": text, **{k: v for k, v in row_dict.items() if k != text_field and k != "text"}}
            return
        except ImportError:
            raise ImportError("需要安装 pyarrow 或 pandas: pip install pyarrow pandas")

    table = pq.read_table(file_path)

    # 查找文本列名
    columns = table.column_names
    actual_text_field = text_field
    if text_field not in columns:
        # 尝试常见字段名
        for candidate in ["text", "content", "passage", "raw_content", "document", "body", "article"]:
            if candidate in columns:
                actual_text_field = candidate
                break

    for i in range(len(table)):
        row = {col: table.column(col)[i].as_py() for col in columns}
        text = _extract_text(row, actual_text_field)
        if text:
            if actual_text_field != "text":
                row["text"] = text
            yield row


def read_txt_files(file_path: str) -> Iterator[Dict]:
    """
    读取纯文本文件。

    策略：
    - 每个 .txt 文件视为一篇文档
    - 支持 .txt.gz 压缩
    """
    open_func = open
    mode = "r"
    if file_path.endswith(".gz"):
        open_func = gzip.open
        mode = "rt"

    with open_func(file_path, mode, encoding="utf-8", errors="ignore") as f:
        text = f.read().strip()

    if text:
        yield {"text": text}


def read_csv_file(file_path: str, text_field: str = "text",
                  delimiter: str = ",") -> Iterator[Dict]:
    """
    读取 CSV/TSV 文件。

    Benchmark 数据（如 MMLU、C-Eval）通常以 CSV 格式提供。
    """
    open_func = open
    mode = "r"
    if file_path.endswith(".gz"):
        open_func = gzip.open
        mode = "rt"

    if file_path.endswith(".tsv"):
        delimiter = "\t"

    with open_func(file_path, mode, encoding="utf-8", errors="ignore") as f:
        # 尝试检测是否有 header
        sample = f.read(4096)
        f.seek(0)

        # 检测是否有 header（如果第一行包含 "text", "question" 等常见字段名）
        first_line = sample.split("\n")[0] if sample else ""
        has_header = any(kw in first_line.lower() for kw in
                         ["text", "question", "content", "passage", "sentence",
                          "label", "answer", "subject"])

        if has_header:
            reader = csv.DictReader(f, delimiter=delimiter)
            for row in reader:
                text = _extract_text(dict(row), text_field)
                if text:
                    yield {"text": text, **{k: v for k, v in row.items() if k != text_field}}
        else:
            # 无 header，MMLU 典型格式：question,A,B,C,D,answer
            reader = csv.reader(f, delimiter=delimiter)
            for row in reader:
                if row:
                    # 将所有列拼接（或取第一列作为 question）
                    if len(row) >= 5:
                        # MMLU 格式：question, choiceA, choiceB, choiceC, choiceD, answer
                        question = row[0]
                        choices = row[1:-1] if len(row) > 2 else []
                        answer = row[-1] if len(row) > 1 else ""
                        text = question
                        if choices:
                            for i, c in enumerate(choices):
                                text += f"\n({chr(65 + i)}) {c}"
                        yield {"text": text, "answer": answer}
                    else:
                        text = " ".join(row).strip()
                        if text:
                            yield {"text": text}


# ============================================================
# 辅助函数
# ============================================================

def _extract_text(obj: Dict, text_field: str) -> Optional[str]:
    """
    从字典中提取文本内容。

    支持嵌套字段（如 "meta.content"）和多候选字段名。
    """
    if not isinstance(obj, dict):
        return None

    # 直接匹配
    if text_field in obj:
        val = obj[text_field]
        if isinstance(val, str):
            return val.strip() if val.strip() else None
        elif isinstance(val, list):
            # 有些数据集 text 是段落列表
            return "\n".join(str(v) for v in val if v).strip() or None
        return str(val).strip() if val else None

    # 嵌套字段（如 "meta.content"）
    if "." in text_field:
        parts = text_field.split(".")
        current = obj
        for part in parts:
            if isinstance(current, dict) and part in current:
                current = current[part]
            else:
                current = None
                break
        if current and isinstance(current, str):
            return current.strip() if current.strip() else None

    # 候选字段名 fallback
    candidates = ["text", "content", "passage", "raw_content", "document",
                  "body", "article", "sentence", "question", "title"]
    for candidate in candidates:
        if candidate in obj:
            val = obj[candidate]
            if isinstance(val, str) and val.strip():
                return val.strip()

    return None


def generate_doc_id(text: str, source: str, index: int) -> str:
    """生成文档唯一 ID。"""
    content = f"{source}_{index}_{text[:100]}"
    return hashlib.md5(content.encode("utf-8")).hexdigest()[:16]


# ============================================================
# 主转换函数
# ============================================================

def convert_source(
        source_config: Dict,
        output_dir: str,
        max_docs_per_file: int = 50000,
) -> Dict[str, int]:
    """
    转换单个数据源为标准 JSONL。

    Args:
        source_config: 数据源配置，包含：
            - path: 输入路径（文件或目录）
            - lang: 语言（"zh" / "en"）
            - format: 格式（"jsonl", "parquet", "json", "txt", "csv", "hf_dataset"）
            - text_field: 文本字段名（默认 "text"）
            - source_tag: 来源标签（如 "zhwiki", "c4"）
            - glob_pattern: 文件匹配模式（可选，如 "*.jsonl.gz"）
        output_dir: 输出根目录（data/raw/）
        max_docs_per_file: 每个输出 JSONL 文件的最大文档数

    Returns:
        {"total": int, "output_files": int}
    """
    logger = setup_logging()

    input_path = source_config["path"]
    lang = source_config["lang"]
    fmt = source_config["format"]
    text_field = source_config.get("text_field", "text")
    source_tag = source_config.get("source_tag", "unknown")
    glob_pattern = source_config.get("glob_pattern", None)
    csv_delimiter = source_config.get("delimiter", ",")
    hf_split = source_config.get("split", "train")

    # 确定语言子目录
    lang_dir = "chinese" if lang == "zh" else "english"
    out_dir = os.path.join(output_dir, lang_dir)
    os.makedirs(out_dir, exist_ok=True)

    # 收集输入文件
    input_files = []
    if os.path.isfile(input_path):
        input_files = [input_path]
    elif os.path.isdir(input_path):
        if fmt == "hf_dataset":
            input_files = [input_path]  # 整个目录
        elif glob_pattern:
            input_files = sorted(glob.glob(os.path.join(input_path, glob_pattern)))
            if not input_files:
                # 递归搜索
                input_files = sorted(glob.glob(os.path.join(input_path, "**", glob_pattern), recursive=True))
        else:
            # 自动检测
            ext_map = {
                "jsonl": ["*.jsonl", "*.jsonl.gz", "*.jsonl.zst"],
                "json": ["*.json", "*.json.gz"],
                "parquet": ["*.parquet"],
                "txt": ["*.txt", "*.txt.gz"],
                "csv": ["*.csv", "*.csv.gz", "*.tsv"],
            }
            patterns = ext_map.get(fmt, ["*.*"])
            for pattern in patterns:
                input_files.extend(glob.glob(os.path.join(input_path, "**", pattern), recursive=True))
            input_files = sorted(set(input_files))

    if not input_files:
        logger.warning(f"  ⚠️ 未找到文件: {input_path} (format={fmt})")
        return {"total": 0, "output_files": 0}

    logger.info(f"  📂 {source_tag}: {len(input_files)} 个输入文件")

    # 选择读取器
    reader_map = {
        "jsonl": read_jsonl_file,
        "json": read_json_file,
        "parquet": read_parquet_file,
        "txt": read_txt_files,
        "csv": read_csv_file,
    }

    reader_func = reader_map.get(fmt)
    if not reader_func:
        logger.error(f"  不支持的格式: {fmt}")
        return {"total": 0, "output_files": 0}

    # 转换并写入
    total_docs = 0
    file_index = 0
    buffer = []

    for input_file in tqdm(input_files, desc=f"  转换 {source_tag}"):
        try:
            if fmt == "jsonl":
                records = reader_func(input_file, text_field)
            elif fmt == "json":
                records = reader_func(input_file, text_field)
            elif fmt == "parquet":
                records = reader_func(input_file, text_field)
            elif fmt == "txt":
                records = reader_func(input_file)
            elif fmt == "csv":
                records = reader_func(input_file, text_field, csv_delimiter)
            elif fmt == "arrow":
                records = reader_func(input_file, text_field)
            elif fmt == "hf_dataset":
                records = reader_func(input_file, text_field, hf_split)
            else:
                continue

            for record in records:
                text = record.get("text", "").strip()
                if not text:
                    continue

                # 标准化输出格式
                doc = {
                    "text": text,
                    "source": source_tag,
                    "id": generate_doc_id(text, source_tag, total_docs),
                }
                # 保留原始有用的元数据
                for meta_key in ["title", "url", "timestamp", "category", "subject"]:
                    if meta_key in record:
                        doc[meta_key] = record[meta_key]

                buffer.append(doc)
                total_docs += 1

                # 写满一个文件
                if len(buffer) >= max_docs_per_file:
                    out_path = os.path.join(out_dir, f"{source_tag}_{file_index:04d}.jsonl")
                    _write_buffer(buffer, out_path)
                    buffer = []
                    file_index += 1

        except Exception as e:
            logger.warning(f"  ⚠️ 读取失败: {input_file}: {e}")
            continue

    # 写入剩余
    if buffer:
        out_path = os.path.join(out_dir, f"{source_tag}_{file_index:04d}.jsonl")
        _write_buffer(buffer, out_path)
        file_index += 1

    logger.info(f"  ✅ {source_tag}: {total_docs:,} 篇文档 → {file_index} 个 JSONL 文件")
    return {"total": total_docs, "output_files": file_index}


def _write_buffer(buffer: List[Dict], output_path: str):
    """将缓冲区写入 JSONL 文件。"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for doc in buffer:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")


def convert_benchmark(
        benchmark_config: Dict,
        output_dir: str,
) -> Dict[str, int]:
    """
    转换 Benchmark 数据为标准 JSONL（用于防污染检测）。

    Benchmark 数据格式多样：
    - MMLU: CSV（无 header）
    - C-Eval: CSV（有 header）
    - CMMLU: CSV
    - GSM8K: JSONL
    - HumanEval: JSONL
    - 等等

    Args:
        benchmark_config: Benchmark 配置
        output_dir: 输出目录（data/benchmarks/）
    """
    logger = setup_logging()
    os.makedirs(output_dir, exist_ok=True)

    total = 0

    for bm_name, bm_cfg in benchmark_config.items():
        input_path = bm_cfg["path"]
        fmt = bm_cfg.get("format", "csv")
        text_field = bm_cfg.get("text_field", "question")
        glob_pattern = bm_cfg.get("glob_pattern", None)
        splits = bm_cfg.get("splits", ["test", "val", "dev", "validation"])

        logger.info(f"  处理 Benchmark: {bm_name}")

        all_records = []

        # 收集文件
        if os.path.isfile(input_path):
            files = [input_path]
        elif os.path.isdir(input_path):
            files = []
            # 查找指定 split 目录
            for split in splits:
                split_dir = os.path.join(input_path, split)
                if os.path.isdir(split_dir):
                    if glob_pattern:
                        files.extend(glob.glob(os.path.join(split_dir, glob_pattern)))
                    else:
                        for ext in ["*.csv", "*.tsv", "*.jsonl", "*.json", "*.parquet"]:
                            files.extend(glob.glob(os.path.join(split_dir, ext)))

            # 也查找根目录
            if not files:
                for ext in ["*.csv", "*.tsv", "*.jsonl", "*.json", "*.parquet"]:
                    files.extend(glob.glob(os.path.join(input_path, "**", ext), recursive=True))

            # 只保留 test/val/dev 相关（排除 train）
            files = [f for f in files if "train" not in os.path.basename(f).lower()]
            files = sorted(set(files))
        else:
            logger.warning(f"  ⚠️ 路径不存在: {input_path}")
            continue

        for fp in files:
            try:
                ext = _get_ext(fp)
                if ext in [".csv", ".tsv"]:
                    delimiter = "\t" if ext == ".tsv" else ","
                    records = list(read_csv_file(fp, text_field, delimiter))
                elif ext in [".jsonl", ".jsonl.gz"]:
                    records = list(read_jsonl_file(fp, text_field))
                elif ext == ".json":
                    records = list(read_json_file(fp, text_field))
                elif ext == ".parquet":
                    records = list(read_parquet_file(fp, text_field))
                else:
                    continue

                for r in records:
                    r["source"] = bm_name
                    r["benchmark"] = bm_name
                    r["file"] = os.path.basename(fp)
                all_records.extend(records)

            except Exception as e:
                logger.warning(f"  ⚠️ 读取 benchmark 文件失败: {fp}: {e}")

        if all_records:
            out_path = os.path.join(output_dir, f"{bm_name}.jsonl")
            _write_buffer(all_records, out_path)
            total += len(all_records)
            logger.info(f"  ✅ {bm_name}: {len(all_records)} 条 → {out_path}")

    return {"total": total}


def _get_ext(file_path: str) -> str:
    """获取文件扩展名（支持双扩展名如 .jsonl.gz）。"""
    name = os.path.basename(file_path).lower()
    if name.endswith(".jsonl.gz"):
        return ".jsonl.gz"
    if name.endswith(".jsonl.zst"):
        return ".jsonl.zst"
    if name.endswith(".json.gz"):
        return ".json.gz"
    if name.endswith(".txt.gz"):
        return ".txt.gz"
    if name.endswith(".csv.gz"):
        return ".csv.gz"
    return os.path.splitext(name)[1]


# ============================================================
# 数据源配置
# ============================================================

# 语料来源配置
SOURCE_CONFIG = {
    # ===== 中文语料 =====

    "zhwiki": {
        "path": "data/downloads/zhwiki",
        "lang": "zh",
        "format": "jsonl",
        "text_field": "content",
        "source_tag": "zhwiki",
        "glob_pattern": "*.jsonl*",  # 匹配 .jsonl, .jsonl.gz 等
    },

    "webnovel": {
        "path": "data/downloads/webnovel",
        "lang": "zh",
        "format": "jsonl",
        "text_field": "text",
        "source_tag": "webnovel",
        "glob_pattern": "*.jsonl",
    },

    "skypile": {
        "path": "data/downloads/skypile",  # SkyPile-150B (Parquet)
        "lang": "zh",
        "format": "jsonl",
        "text_field": "text",
        "source_tag": "skypile",
        "glob_pattern": "*.jsonl",
    },

    "thucnews": {
        "path": "data/downloads/thucnews",  # THUCNews
        "lang": "zh",
        "format": "txt",  # 每个 txt 文件是一篇新闻
        "text_field": "text",
        "source_tag": "thucnews",
        "glob_pattern": "*.txt",
    },

    "zhihu_qa": {
        "path": "data/downloads/zhihu",  # 知乎问答
        "lang": "zh",
        "format": "parquet",
        "text_field": "RESPONSE",
        "source_tag": "zhihu",
        "glob_pattern": "*.parquet",
    },

    # ===== 英文语料 =====

    "c4_en": {
        "path": "data/downloads/c4_en",  # C4 英文
        "lang": "en",
        "format": "json",
        "text_field": "text",
        "source_tag": "c4",
        "glob_pattern": "*.json.gz",
    },

    "enwiki": {
        "path": "data/downloads/enwiki",  # 英文维基
        "lang": "en",
        "format": "csv",
        "text_field": "text",
        "source_tag": "enwiki",
        "glob_pattern": "*.csv",
    },

    "slimpajama": {
        "path": "data/downloads/slimpajama",
        "lang": "en",
        "format": "parquet",
        "text_field": "text",
        "source_tag": "slimpajama",
        "glob_pattern": "*.parquet",
    },
}

# Benchmark 配置（防污染用）
BENCHMARK_CONFIG = {
    "mmlu": {
        "path": "data/downloads/mmlu",
        "format": "csv",
        "text_field": "question",
        "splits": ["test", "val"],
        "glob_pattern": "*.csv",
    },
    "cmmlu": {
        "path": "data/downloads/cmmlu",
        "format": "csv",
        "text_field": "Question",
        "splits": ["test"],
        "glob_pattern": "*.csv",
    },
    "hellaswag": {
        "path": "data/downloads/hellaswag",
        "format": "parquet",
        "text_field": "ctx",
        "splits": ["val", "test"],
        "glob_pattern": "*.parquet",
    },
}


# ============================================================
# 主函数
# ============================================================

def main():
    logger = setup_logging(log_file="reports/00_prepare_raw.log")
    config = load_config()
    ensure_dirs(config)

    raw_dir = config["paths"]["raw_dir"]
    benchmarks_dir = config["paths"]["benchmarks_dir"]

    logger.info("=" * 70)
    logger.info("📦 步骤0：原始语料格式整理")
    logger.info("=" * 70)

    # ===== 1. 转换训练语料 =====
    logger.info("\n📄 [1/2] 转换训练语料...")
    all_stats = {}

    for source_name, source_cfg in SOURCE_CONFIG.items():
        if not os.path.exists(source_cfg["path"]):
            logger.info(f"  ⏭️  跳过 {source_name}（路径不存在: {source_cfg['path']}）")
            continue

        logger.info(f"\n  处理: {source_name}")
        stats = convert_source(source_cfg, raw_dir)
        all_stats[source_name] = stats

    # ===== 2. 转换 Benchmark =====
    logger.info("\n📋 [2/2] 转换 Benchmark 数据...")

    bm_total = 0
    for bm_name, bm_cfg in BENCHMARK_CONFIG.items():
        if not os.path.exists(bm_cfg["path"]):
            logger.info(f"  ⏭️  跳过 {bm_name}（路径不存在: {bm_cfg['path']}）")
            continue

    bm_stats = convert_benchmark(
        {k: v for k, v in BENCHMARK_CONFIG.items() if os.path.exists(v["path"])},
        benchmarks_dir,
    )

    # ===== 3. 汇总 =====
    logger.info("\n" + "=" * 70)
    logger.info("📊 转换汇总")
    logger.info("=" * 70)

    total_docs = 0
    zh_docs = 0
    en_docs = 0

    for source_name, stats in all_stats.items():
        n = stats.get("total", 0)
        total_docs += n
        lang = SOURCE_CONFIG[source_name]["lang"]
        if lang == "zh":
            zh_docs += n
        else:
            en_docs += n
        logger.info(f"  {source_name}: {n:,} 篇")

    logger.info(f"\n  总计: {total_docs:,} 篇（中文 {zh_docs:,} + 英文 {en_docs:,}）")
    logger.info(f"  Benchmark: {bm_stats.get('total', 0)} 条")

    # 列出生成的文件
    logger.info("\n📁 生成的 raw 文件:")
    for lang_dir in ["chinese", "english"]:
        d = os.path.join(raw_dir, lang_dir)
        files = sorted(glob.glob(os.path.join(d, "*.jsonl")))
        logger.info(f"  {d}/: {len(files)} 个文件")
        for f in files[:5]:
            logger.info(f"    {os.path.basename(f)}")
        if len(files) > 5:
            logger.info(f"    ... 及其他 {len(files) - 5} 个")

    bm_files = sorted(glob.glob(os.path.join(benchmarks_dir, "*.jsonl")))
    logger.info(f"  {benchmarks_dir}/: {len(bm_files)} 个文件")
    for f in bm_files:
        logger.info(f"    {os.path.basename(f)}")

    logger.info("\n✅ 数据整理完成！")

    # 保存统计
    stats_path = os.path.join("reports", "00_raw_data_stats.json")
    os.makedirs("reports", exist_ok=True)
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump({
            "sources": all_stats,
            "benchmarks": bm_stats,
            "total_docs": total_docs,
            "zh_docs": zh_docs,
            "en_docs": en_docs,
        }, f, indent=2, ensure_ascii=False)
    logger.info(f"统计信息: {stats_path}")


if __name__ == "__main__":
    main()