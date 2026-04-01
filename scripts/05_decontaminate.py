"""步骤5：防污染检测"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import load_config, ensure_dirs, setup_logging
from src.decontaminate import run_decontamination

if __name__ == "__main__":
    logger = setup_logging(log_file="reports/05_decontaminate_1.log")
    logger.info("步骤5：防污染检测")
    config = load_config()
    ensure_dirs(config)
    stats = run_decontamination(config)
    logger.info(f"完成: {stats}")