"""步骤1：语言检测与分流"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import load_config, ensure_dirs, setup_logging
from src.lang_detect import run_language_detection

if __name__ == "__main__":
    logger = setup_logging()
    logger.info("步骤1：语言检测与分流")
    config = load_config()
    ensure_dirs(config)
    stats = run_language_detection(config)
    logger.info(f"完成: {stats}")