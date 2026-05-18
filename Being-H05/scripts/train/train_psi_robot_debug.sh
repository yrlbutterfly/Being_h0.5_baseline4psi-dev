# !/bin/bash
# Fine-tune Being-H05-2B on the local PsiRobot LeRobot dataset.

export PYTHONPATH=.
export NCCL_IB_DISABLE=0
export NO_ALBUMENTATIONS_UPDATE=1

# ============ Model and Data Paths ============
PRETRAIN_MODEL="${PRETRAIN_MODEL:-/share_data/yanruilin/models/InternVL3_5-2B}"
EXPERT_MODEL="${EXPERT_MODEL:-/share_data/yanruilin/models/Qwen3-0.6B}"
RESUME_PATH="${RESUME_PATH:-/share_data/louwenjie/Being_h0.5_baseline4psi/Being-H05/Being-H05-2B}"

EMBODIMENT="psi_robot"
EMBODIMENT_DATASET="psi_debug"
DATASET_CONFIG_FILE="configs/posttrain/${EMBODIMENT}/${EMBODIMENT_DATASET}.yaml"
SAVE_MERGED_META=True

# ============ Training Configuration ============
NUM_GPUS="${NUM_GPUS:-8}"
MAX_STEPS="${MAX_STEPS:-72000}"
SAVE_STEPS="${SAVE_STEPS:-5000}"
SAVE_STEPS_START="${SAVE_STEPS_START:-0}"
SAVE_MODEL_ONLY="${SAVE_MODEL_ONLY:-False}"
EVAL_STEPS="${EVAL_STEPS:-500}"
# Number of whole episodes held out for validation.
VALIDATION_NUM_EPISODES="${VALIDATION_NUM_EPISODES:-15}"
VALIDATION_SEED="${VALIDATION_SEED:-42}"
# Number of validation frame-step samples evaluated per GPU at each eval.
# Use -1 to evaluate the full held-out validation split.
VALIDATION_EVAL_STEPS_PER_GPU="${VALIDATION_EVAL_STEPS_PER_GPU:--1}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-5}"
WARMUP_RATIO="${WARMUP_RATIO:-0.05}"

# ============ Data Loading ============
NUM_WORKERS="${NUM_WORKERS:-4}"
PREFETCH_FACTOR="${PREFETCH_FACTOR:-4}"

# ============ Sequence Configuration ============
MAX_NUM_TOKENS="${MAX_NUM_TOKENS:-8704}"
EXPECTED_NUM_TOKENS="${EXPECTED_NUM_TOKENS:-8192}"
PREFER_BUFFER_BEFORE="${PREFER_BUFFER_BEFORE:-4096}"
MAX_BUFFER_SIZE="${MAX_BUFFER_SIZE:-4}"
ATTN_MODE="${ATTN_MODE:-causal}"

# ============ Image / Action Configuration ============
FORCE_IMAGE_SIZE="${FORCE_IMAGE_SIZE:-224}"
MAX_VIEW_NUM="${MAX_VIEW_NUM:--1}"
USE_FIXED_VIEW="${USE_FIXED_VIEW:-False}"
DOWN_SAMPLE_RATIO="${DOWN_SAMPLE_RATIO:-0.5}"
ACTION_CHUNK_LENGTH="${ACTION_CHUNK_LENGTH:-16}"

# ============ Freezing Configuration ============
FREEZE_MLLM="${FREEZE_MLLM:-False}"
FREEZE_VIT_MLP="${FREEZE_VIT_MLP:-False}"

# ============ MPG / RTC Configuration ============
USE_MPG="${USE_MPG:-True}"
MPG_LAMBDA="${MPG_LAMBDA:-0.1}"
MPG_NUM_PROJECTIONS="${MPG_NUM_PROJECTIONS:-32}"
MPG_REFINEMENT_ITERS="${MPG_REFINEMENT_ITERS:-1}"
MPG_GATE_TEMPERATURE="${MPG_GATE_TEMPERATURE:-1.0}"
MPG_USE_STOP_GRADIENT="${MPG_USE_STOP_GRADIENT:-True}"
USE_TRAINING_TIME_RTC="${USE_TRAINING_TIME_RTC:-True}"
SIMULATED_DELAY="${SIMULATED_DELAY:-10}"
RTC_DELAY_EXP_WEIGHT="${RTC_DELAY_EXP_WEIGHT:-False}"
USE_INFERENCE_PREFIX_OVERWRITE="${USE_INFERENCE_PREFIX_OVERWRITE:-True}"

# ============ Output Configuration ============
MODEL_NAME="post-${EMBODIMENT_DATASET}_Being-H05-2B_chunk-${ACTION_CHUNK_LENGTH}_$(date +%Y%m%d_%H%M%S)_rtc_with_val"
OUTPUT_ROOT="${OUTPUT_ROOT:-//share_data/yanruilin/Being_h0.5_baseline4psi/Being-H05/outputs}"
OUTPUT_DIR="${OUTPUT_ROOT}/${MODEL_NAME}"
LOG_DIR="${OUTPUT_ROOT}/tensorboard"
LOG_FILE="${OUTPUT_DIR}/training.log"

mkdir -p "${OUTPUT_DIR}"
cp "$0" "${OUTPUT_DIR}/"
mkdir -p "${OUTPUT_DIR}/code"
cp -r BeingH "${OUTPUT_DIR}/code/"

torchrun \
  --nnodes=1 \
  --node_rank=0 \
  --nproc_per_node=${NUM_GPUS} \
  --master_port=29106 \
  BeingH/train/train.py \
  --mllm_path ${PRETRAIN_MODEL} \
  --expert_path ${EXPERT_MODEL} \
  --resume_from ${RESUME_PATH} \
  --resume_model_only True \
  --layer_module Qwen3MoTDecoderLayer \
  --use_expert True \
  --use_flow_matching True \
  --llm_qk_norm True \
  --freeze_mllm ${FREEZE_MLLM} \
  --freeze_vit_mlp ${FREEZE_VIT_MLP} \
  --action_chunk_length ${ACTION_CHUNK_LENGTH} \
  --max_num_tokens ${MAX_NUM_TOKENS} \
  --max_num_tokens_per_sample ${MAX_NUM_TOKENS} \
  --expected_num_tokens ${EXPECTED_NUM_TOKENS} \
  --prefer_buffer_before ${PREFER_BUFFER_BEFORE} \
  --max_buffer_size ${MAX_BUFFER_SIZE} \
  --attn_mode ${ATTN_MODE} \
  --max_view_num ${MAX_VIEW_NUM} \
  --use_fixed_view ${USE_FIXED_VIEW} \
  --force_image_size ${FORCE_IMAGE_SIZE} \
  --down_sample_ratio ${DOWN_SAMPLE_RATIO} \
  --dataset_config_file ${DATASET_CONFIG_FILE} \
  --save_merged_metadata ${SAVE_MERGED_META} \
  --conv_style "being_h0" \
  --vision_select_layer -1 \
  --prompt_template long \
  --output_dir ${OUTPUT_DIR} \
  --logging_dir ${LOG_DIR} \
  --num_workers ${NUM_WORKERS} \
  --prefetch_factor ${PREFETCH_FACTOR} \
  --max_steps ${MAX_STEPS} \
  --save_model_only ${SAVE_MODEL_ONLY} \
  --save_steps ${SAVE_STEPS} \
  --save_steps_start ${SAVE_STEPS_START} \
  --eval_steps ${EVAL_STEPS} \
  --validation_num_episodes ${VALIDATION_NUM_EPISODES} \
  --validation_seed ${VALIDATION_SEED} \
  --validation_eval_steps_per_gpu ${VALIDATION_EVAL_STEPS_PER_GPU} \
  --logging_steps 50 \
  --learning_rate ${LEARNING_RATE} \
  --weight_decay ${WEIGHT_DECAY} \
  --warmup_ratio ${WARMUP_RATIO} \
  --lr_scheduler cosine \
  --grad_checkpoint False \
  --gradient_accumulation_steps 1 \
  --use_mpg ${USE_MPG} \
  --mpg_lambda ${MPG_LAMBDA} \
  --mpg_num_projections ${MPG_NUM_PROJECTIONS} \
  --mpg_refinement_iters ${MPG_REFINEMENT_ITERS} \
  --mpg_gate_temperature ${MPG_GATE_TEMPERATURE} \
  --mpg_use_stop_gradient ${MPG_USE_STOP_GRADIENT} \
  --use_training_time_rtc ${USE_TRAINING_TIME_RTC} \
  --simulated_delay ${SIMULATED_DELAY} \
  --rtc_delay_exp_weight ${RTC_DELAY_EXP_WEIGHT} \
  --use_inference_prefix_overwrite ${USE_INFERENCE_PREFIX_OVERWRITE} \
  2>&1 | tee "${LOG_FILE}"

echo "=========================================="
echo "Training Complete!"
echo "Output: ${OUTPUT_DIR}"
echo "Log: ${LOG_FILE}"
echo "=========================================="
