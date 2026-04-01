"""步骤6：训练 SentencePiece Tokenizer"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import load_config, ensure_dirs, setup_logging
from src.tokenizer_trainer import run_tokenizer_training

if __name__ == "__main__":
    logger = setup_logging(log_file="reports/06_train_tokenizer.log")
    logger.info("步骤6：SentencePiece Tokenizer 训练")
    config = load_config()
    ensure_dirs(config)
    result = run_tokenizer_training(config)
    logger.info(f"完成: {result}")