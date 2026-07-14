#!/bin/bash
# 跨域泛化能力测试脚本 (Cross-Dataset Generalization Test)

# 要测试的模型检查点路径 (以 CUHK-PEDES 训练出的模型为例)
#CHECKPOINT_DIR="/app/IADP-main/run_logs/CUHK-PEDES_without_pre/CUHK-PEDES-4090/2026-01-24 11-09"
#CHECKPOINT_DIR="/app/IADP-main/run_logs/ICFG-PEDES_without_pre/ICFG-PEDES-4090/2026-03-06 15-40"
CHECKPOINT_DIR="/app/IADP-main/run_logs/RSTPReid_without_pre/RSTPReid-4090/2026-02-03 01-51"
#CHECKPOINT_DIR="/app/IADP-main/run_logs/UFine6926_without_pre/UFine6926-4090/2026-03-16 01-21"
ROOT_DIR="/app/data1/data"

# 测试的目标数据集名称
#TARGET_DATASET="CUHK-PEDES"
#TARGET_DATASET="ICFG-PEDES"
#TARGET_DATASET="RSTPReid"
TARGET_DATASET="UFine6926"
CUDA_VISIBLE_DEVICES=1 python test.py \
    --checkpoint_dir "$CHECKPOINT_DIR" \
    --dataset_name "$TARGET_DATASET" \
    --root_dir "$ROOT_DIR"
