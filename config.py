"""Central place to tweak every knob.

Two profiles are described inline:
  - CPU smoke test  -> defaults below (USE_4BIT = False, tiny steps)
  - GPU real run    -> flip USE_4BIT = True and bump MAX_STEPS / BATCH_SIZE
"""

# ---- Model ----
# Gated. Run `huggingface-cli login` after accepting the license at
# https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct
MODEL_ID = "meta-llama/Llama-3.2-1B-Instruct"

# ---- Data ----
TRAIN_FILE = "data/train.jsonl"
MAX_SEQ_LEN = 512  # bump to 1024-2048 on GPU

# ---- LoRA ----
LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05
# Standard target modules for Llama-family attention + MLP projections.
LORA_TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]

# ---- Quantization ----
# Set True only when running on a CUDA GPU (requires bitsandbytes).
USE_4BIT = False

# ---- Training ----
OUTPUT_DIR = "outputs"
BATCH_SIZE = 1                 # per-device; raise on GPU
GRAD_ACCUM_STEPS = 4
LEARNING_RATE = 2e-4
NUM_EPOCHS = 1
MAX_STEPS = 20                 # CPU smoke test; set to -1 to use NUM_EPOCHS on GPU
LOGGING_STEPS = 2
SAVE_STEPS = 20
WARMUP_RATIO = 0.03
SEED = 42
