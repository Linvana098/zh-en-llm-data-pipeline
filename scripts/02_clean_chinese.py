"""步骤2：中文数据清洗"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import load_config, ensure_dirs, setup_logging
from src.clean_zh import run_chinese_cleaning

if __name__ == "__main__":
    logger = setup_logging()
    logger.info("步骤2：中文数据清洗")
    config = load_config()
    ensure_dirs(config)
    stats = run_chinese_cleaning(config)
    logger.info(f"完成: {stats}")