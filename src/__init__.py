"""
pretrain_data_engine.src
========================
中英文混合预训练数据工程系统 - 核心功能模块包

模块列表：
- utils:             通用工具函数（配置/日志/文件IO）
- lang_detect:       语言检测与分流
- clean_zh:          中文数据清洗（繁简/HTML/乱码/规则）
- clean_en:          英文数据清洗（HTML/boilerplate/规则）
- dedup:             去重（MinHash + LSH）
- ppl_scorer:        困惑度质量打分（GPT-2）
- decontaminate:     防污染检测（n-gram overlap）
- tokenizer_trainer: SentencePiece Tokenizer 训练
- tokenize_and_pack: Tokenize + Packing（生成 bin/idx）
- mixture_builder:   Data Mixture 构建（3组配比）
- data_report:       数据质量报告生成（含PPL分布图）

数据流：
raw → detected → cleaned → deduped → ppl_scored → decontaminated
→ tokenizer训练 → tokenize+pack → mixture构建 → 报告生成
"""