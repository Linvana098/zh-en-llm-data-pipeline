"""步骤7：Tokenize + Packing"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import load_config, ensure_dirs, setup_logging
from src.tokenize_and_pack import run_tokenize_and_pack

if __name__ == "__main__":
    logger = setup_logging(log_file="reports/07_tokenize_and_pack.log")
    logger.info("步骤7：Tokenize + Packing")
    config = load_config()
    ensure_dirs(config)
    stats = run_tokenize_and_pack(config)
    logger.info(f"完成: {stats}")