```
pretrain_data_engine/
│
├── README.md                          # 项目目录结构
├── requirements.txt                   # 依赖
│
├── configs/
│   └── data_config.yaml               # 全局配置
│
├── scripts/                           # 可执行主流程脚本
│   ├── 00_download_data.py            # 数据准备
│   ├── 01_language_detect.py          # 语言检测
│   ├── 02_clean_chinese.py            # 中文清洗
│   ├── 03_clean_english.py            # 英文清洗
│   ├── 04_dedup.py                    # 去重（MinHash+LSH）
│   ├── 04b_ppl_scoring.py             # PPL 困惑度打分
│   ├── 05_decontaminate.py            # 防污染
│   ├── 06_train_tokenizer.py          # SentencePiece Tokenizer 训练
│   ├── 07_tokenize_and_pack.py        # Tokenize + Packing
│   ├── 08_build_mixtures.py           # 构建 3 组 Data Mixture
│   └── 09_data_report.py              # 生成数据质量报告
│
├── src/                               # 核心模块
│   ├── __init__.py
│   ├── utils.py                       # 通用工具（路径/日志/文件IO）
│   ├── lang_detect.py                 # 语言检测器
│   ├── clean_zh.py                    # 中文清洗器
│   ├── clean_en.py                    # 英文清洗器
│   ├── dedup.py                       # 去重模块
│   ├── ppl_scorer.py                  # PPL 打分器
│   ├── decontaminate.py               # 防污染检测器
│   ├── tokenizer_trainer.py           # Tokenizer 训练器
│   ├── tokenize_and_pack.py           # Tokenize+Packing 处理器
│   ├── mixture_builder.py             # Data Mixture 构建器
│   └── data_report.py                 # 数据报告生成器
│
├── data/                              # 数据目录（自动创建）
│   ├── raw/
│   │   ├── chinese/                   # 中文原始语料
│   │   └── english/                   # 英文原始语料
│   ├── detected/
│   │   ├── zh/
│   │   └── en/
│   ├── cleaned/
│   │   ├── zh/
│   │   └── en/
│   ├── deduped/
│   │   ├── zh/
│   │   └── en/
│   ├── ppl_scored/                    # PPL 打分输出目录
│   │   ├── zh/
│   │   │   ├── zh_ppl_scored.jsonl    # 带 ppl 字段的全量数据
│   │   │   └── high_quality/          # PPL 筛选的高质量子集
│   │   └── en/
│   ├── decontaminated/
│   │   ├── zh/
│   │   └── en/
│   ├── tokenizer/                     # SentencePiece 模型
│   ├── tokenized/                     # Tokenized + Packed 数据
│   ├── mixtures/                      # 3 组 Mixture 输出
│   │   ├── mix_a/                     # 中文主导 70:30
│   │   ├── mix_b/                     # 均衡 50:50
│   │   └── mix_c/                     # 英文主导 30:70
│   └── benchmarks/                    # 防污染用 benchmark（C-Eval/MMLU等）
│
├── reports/                           # 报告输出
│   ├── data_quality_report.md         # 主报告（含 PPL 分析章节）
│   ├── ppl_distribution_zh.png        # 中文 PPL 分布直方图
│   ├── ppl_distribution_en.png        # 英文 PPL 分布直方图
│   └── pipeline_funnel.png            # 数据处理漏斗图
│
└── .gitignore                       
```