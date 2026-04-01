"""步骤4：去重（MinHash + LSH）"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import load_config, ensure_dirs, setup_logging
from src.dedup import run_deduplication

if __name__ == "__main__":
    logger = setup_logging()
    logger.info("步骤4：去重")
    config = load_config()
    ensure_dirs(config)
    stats = run_deduplication(config)
    logger.info(f"完成: {stats}")