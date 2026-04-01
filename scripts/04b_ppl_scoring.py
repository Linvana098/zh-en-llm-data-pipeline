"""
步骤4b：困惑度（PPL）质量打分
==============================
使用 GPT-2 模型对去重后的中英文语料计算困惑度。
PPL 打分结果用于：
1. 数据质量可视化报告
2. Mix-D（质量优先）的科学筛选依据
3. 替代主观规则打分

运行: python scripts/04b_ppl_scoring.py

注意：首次运行需下载模型（约 800MB），可设置 config 中 enabled: false 跳过。
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import load_config, ensure_dirs, setup_logging
from src.ppl_scorer import run_ppl_scoring

if __name__ == "__main__":
    logger = setup_logging(log_file="reports/04b_ppl_scoring.log")
    logger.info("步骤4b：PPL 困惑度质量打分")
    config = load_config()
    ensure_dirs(config)
    stats = run_ppl_scoring(config)
    logger.info(f"完成: {stats}")