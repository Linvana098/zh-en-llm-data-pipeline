"""步骤9：生成数据质量报告"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import load_config, ensure_dirs, setup_logging
from src.data_report import run_data_report

if __name__ == "__main__":
    logger = setup_logging(log_file="reports/09_data_report.log")
    logger.info("步骤9：数据质量报告")
    config = load_config()
    ensure_dirs(config)
    result = run_data_report(config)
    logger.info(f"完成: {result}")