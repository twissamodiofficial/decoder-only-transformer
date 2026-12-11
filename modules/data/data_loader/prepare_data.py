from modules.data.tokenizer.tokenize_data import TokenizeData
import numpy as np
import os
import modules.config as config


def tokenize_split(tokenizer, split_name, chunk_size=10_000):
    assert config.VOCAB_SIZE <= np.iinfo(np.uint16).max + 1, "token ids must fit in uint16"
    lines = [text.strip() for text in tokenizer.load_data(split_name)["text"] if text.strip()]
    chunks = []
    for start in range(0, len(lines), chunk_size):  # batched encoding runs in parallel
        ids = tokenizer.encode_batch(lines[start:start + chunk_size])
        chunks.append(np.concatenate([np.asarray(row, dtype=np.uint16) for row in ids]))
    return np.concatenate(chunks)


def prepare_data():
    os.makedirs(os.path.dirname(config.TRAIN_DATA_PATH), exist_ok=True)
    if not os.path.exists(config.TRAIN_DATA_PATH) or not os.path.exists(config.VAL_DATA_PATH) or not os.path.exists(config.TEST_DATA_PATH):
        data_tokenizer = TokenizeData()

        if os.path.exists(config.TOKENIZER_PATH):
            data_tokenizer.load_tokenizer()
        else:
            data_tokenizer.train_wikitext_tokenizer()

        if not os.path.exists(config.TRAIN_DATA_PATH):
            train_ids = tokenize_split(data_tokenizer, 'train')
            np.save(config.TRAIN_DATA_PATH, train_ids)
            print(f"Saved {len(train_ids)} train tokens to {config.TRAIN_DATA_PATH}")

        if not os.path.exists(config.VAL_DATA_PATH):
            val_ids = tokenize_split(data_tokenizer, 'validation')
            np.save(config.VAL_DATA_PATH, val_ids)
            print(f"Saved {len(val_ids)} val tokens to {config.VAL_DATA_PATH}")

        if not os.path.exists(config.TEST_DATA_PATH):
            test_ids = tokenize_split(data_tokenizer, 'test')
            np.save(config.TEST_DATA_PATH, test_ids)
            print(f"Saved {len(test_ids)} test tokens to {config.TEST_DATA_PATH}")
            
    else:
        print("Tokenized data already exists, skipping tokenization.")

if __name__ == "__main__":
    prepare_data()