#!/bin/bash
# IADP训练脚本 - UFine6926数据集

# ----------------------------------------------------------------------------
# 1. 环境配置
# ----------------------------------------------------------------------------
DATASET_NAME="UFine6926"
CUDA_DEVICE=0
ROOT_DIR="/app/data1/data"
OUTPUT_DIR="run_logs"
PRE_MODEL_ROOT=""  # 预训练模型路径，留空则不加载
RESUME_CKPT_FILE=""  # 断点续训checkpoint路径，留空则不续训

# 自动检测GPU型号
if command -v nvidia-smi >/dev/null 2>&1; then
    GPU_MODEL=$(nvidia-smi --query-gpu=name --format=csv,noheader --id=$CUDA_DEVICE 2>/dev/null | head -1 | grep -oE '[0-9]{4}' | head -1)
    [ -z "$GPU_MODEL" ] && GPU_MODEL=$(nvidia-smi --query-gpu=name --format=csv,noheader --id=$CUDA_DEVICE 2>/dev/null | head -1 | sed 's/.*\([0-9]\{4\}\).*/\1/')
    [ -z "$GPU_MODEL" ] && GPU_MODEL="unknown"
else
    GPU_MODEL="unknown"
fi
EXPERIMENT_NAME="${DATASET_NAME}-${GPU_MODEL}"

# ----------------------------------------------------------------------------
# 2. 基础训练参数
# ----------------------------------------------------------------------------
BATCH_SIZE=64
GRADIENT_ACCUMULATION_STEPS=1
NUM_EPOCHS=60
LEARNING_RATE=1e-5

# ----------------------------------------------------------------------------
# 3. IADP核心参数
# ----------------------------------------------------------------------------
TAU=0.015
MARGIN=0.1
SELECT_RATIO=0.30
NOISY_RATE=0.0
NOISY_FILE=./noiseindex/${DATASET_NAME}_${NOISY_RATE}.npy

# ----------------------------------------------------------------------------
# 4. SGM/MIRM增强参数
# ----------------------------------------------------------------------------
DECODER_HEADS=8
DECODER_LAYERS=4
DECODER_DROPOUT=0
SGM_WEIGHT=1
CMT_DEPTH=4
MASK_RATIO=0.75
MIRM_WEIGHT=0.5

# ----------------------------------------------------------------------------
# 5. Label Smoothing参数
# ----------------------------------------------------------------------------
LABEL_SMOOTH=0 # Label smoothing系数（0.0关闭，默认0.2）

# ----------------------------------------------------------------------------
# 6. ADF评估参数
# ----------------------------------------------------------------------------
ADF_BGE_WEIGHT=0.3
ADF_TSE_WEIGHT=0.7

# 构建额外参数数组
EXTRA_ARGS=("--auto_find_best_adf")
[ -n "$PRE_MODEL_ROOT" ] && EXTRA_ARGS+=("--pre_model_root" "$PRE_MODEL_ROOT")
[ -n "$RESUME_CKPT_FILE" ] && EXTRA_ARGS+=("--resume" "--resume_ckpt_file" "$RESUME_CKPT_FILE")

# 自动计算GPU数量
NUM_GPUS=$(echo $CUDA_DEVICE | tr ',' '\n' | wc -l)

if [ "$NUM_GPUS" -gt 1 ]; then
    RUN_CMD="torchrun --nproc_per_node=$NUM_GPUS train.py"
else
    RUN_CMD="python train.py"
fi

CUDA_VISIBLE_DEVICES=$CUDA_DEVICE $RUN_CMD \
    --dataset_name $DATASET_NAME \
    --root_dir $ROOT_DIR \
    --output_dir $OUTPUT_DIR \
    --name "${EXPERIMENT_NAME}" \
    --batch_size $BATCH_SIZE \
    --num_epoch $NUM_EPOCHS \
    --lr $LEARNING_RATE \
    --gradient_accumulation_steps $GRADIENT_ACCUMULATION_STEPS \
    --milestones 20 50 \
    --warmup_epochs 5 \
    --noisy_rate $NOISY_RATE \
    --noisy_file $NOISY_FILE \
    --loss_names TAL+sr${SELECT_RATIO}_tau${TAU}_margin${MARGIN}_n${NOISY_RATE}+aug \
    --tau $TAU \
    --margin $MARGIN \
    --select_ratio $SELECT_RATIO \
    --img_aug \
    --txt_aug \
    --pretrain_choice ViT-B/16 \
    --stride_size 16 \
    --text_length 168 \
    --log_period 100 \
    --eval_period 1 \
    --use_mars_enhanced true \
    --decoder_heads $DECODER_HEADS \
    --decoder_layers $DECODER_LAYERS \
    --decoder_dropout $DECODER_DROPOUT \
    --sgm_weight $SGM_WEIGHT \
    --cmt_depth $CMT_DEPTH \
    --mask_ratio $MASK_RATIO \
    --mirm_weight $MIRM_WEIGHT \
    --norm_pix_loss \
    --label_smooth $LABEL_SMOOTH \
    --adf_bge_weight $ADF_BGE_WEIGHT \
    --adf_tse_weight $ADF_TSE_WEIGHT \
    "${EXTRA_ARGS[@]}"
