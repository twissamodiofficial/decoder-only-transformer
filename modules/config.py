MHA_CHECKPOINT_DIR = "checkpoints/mha"
MQA_CHECKPOINT_DIR = "checkpoints/mqa"
GQA_CHECKPOINT_DIR = "checkpoints/gqa"
DATA_VERSION = "wikitext103_bpe16k_cased"  # change when tokenization changes, so old files aren't reused
TRAIN_DATA_PATH = f"data/{DATA_VERSION}/train_ids.npy"
VAL_DATA_PATH = f"data/{DATA_VERSION}/val_ids.npy"
TEST_DATA_PATH = f"data/{DATA_VERSION}/test_ids.npy"
TOKENIZER_PATH = f"data/{DATA_VERSION}/tokenizer.json"
WANDB_PROJECT = "kv-sharing-attention"

VOCAB_SIZE = 16384
EMBED_DIM = 384
NUM_HEADS = 6
NUM_LAYERS = 6
MLP_RATIO = 4
NUM_KV_HEADS = 2

SEQ_LEN = 1024
BATCH_SIZE = 16  # 16 x 1024 = 16,384 tokens per step, same as the 64 x 256 runs
MAX_SEQ_LEN = 1024

LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.01
GRAD_CLIP_MAX_NORM = 1.0

NUM_EPOCHS = 20
SAVE_EVERY = 3

SEED = 42