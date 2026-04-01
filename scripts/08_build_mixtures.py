"""步骤8：构建 4 组 Data Mixture"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import load_config, ensure_dirs, setup_logging
from src.mixture_builder import run_build_mixtures

if __name__ == "__main__":
    logger = setup_logging(log_file="reports/08_build_mixtures.log")
    logger.info("步骤8：构建 Data Mixture")
    config = load_config()
    ensure_dirs(config)
    stats = run_build_mixtures(config)
    logger.info(f"完成: {stats}")