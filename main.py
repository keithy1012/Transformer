from datasets import load_dataset
from transformers import AutoTokenizer
import numpy as np
from Transformer import Transformer
from Optimzer import Optimzer

dataset = load_dataset("opus_books", "en-fr", split="train[:2000]")
#print(dataset[0])

tokenizer_src = AutoTokenizer.from_pretrained("bert-base-uncased") #English
tokenizer_tgt = AutoTokenizer.from_pretrained("camembert-base") #French

SRC_VOCAB = tokenizer_src.vocab_size
TGT_VOCAB = tokenizer_tgt.vocab_size
PAD_IDX = tokenizer_tgt.pad_token_id
EPOCHS = 3
BATCH_SIZE = 8
LR = 1e-4

def encode_pair(example):
    src = tokenizer_src.encode(example["translation"]["en"], max_length=32, truncation=True, padding="max_length")
    tgt = tokenizer_tgt.encode(example["translation"]["fr"], max_length=32, truncation=True, padding="max_length")
    return {"src": src, "tgt": tgt}
dataset = dataset.map(encode_pair)
#print(dataset[0])

def get_batch(dataset, batch_size=8):
    idx = np.random.randint(0, len(dataset), size=batch_size)
    src = np.array([dataset[i]["src"] for i in idx])
    tgt = np.array([dataset[i]["tgt"] for i in idx])
    return src, tgt

model = Transformer(SRC_VOCAB, TGT_VOCAB)
src_batch, tgt_batch = get_batch(dataset)
logits = model(src_batch, tgt_batch)

# Collect all trainable parameters
params = [model.encoder.embedding.W,
          model.decoder.embedding.W,
          model.final_linear.W,
          model.final_linear.b]

optimizer = Optimzer(params, lr=LR)

def cross_entropy_loss(logits, targets, pad_idx):
    B, T, V = logits.shape
    logits = logits.reshape(B * T, V)
    targets = targets.reshape(B * T)

    # Mask out padding tokens
    mask = targets != pad_idx
    masked_logits = logits[mask]
    masked_targets = targets[mask]

    # Compute probabilities (softmax) and log loss
    exp_logits = np.exp(masked_logits - np.max(masked_logits, axis=1, keepdims=True))
    probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
    nll = -np.log(probs[np.arange(len(masked_targets)), masked_targets])
    return np.mean(nll)


def greedy_decode(model, src, tokenizer_tgt, max_len=32):
    start_token = tokenizer_tgt.bos_token_id
    end_token = tokenizer_tgt.eos_token_id
    B = src.shape[0]
    tgt = np.full((B, 1), start_token)

    finished = np.zeros(B, dtype=bool)

    for _ in range(max_len):
        logits = model(src, tgt)  # (B, T, vocab)
        next_token = np.argmax(logits[:, -1, :], axis=-1, keepdims=True)
        tgt = np.concatenate([tgt, next_token], axis=1)

        finished |= (next_token[:, 0] == end_token)
        if np.all(finished):
            break

    return tgt


for epoch in range(EPOCHS):
    losses = []
    for _ in range(len(dataset) // BATCH_SIZE):
        src, tgt = get_batch(dataset, BATCH_SIZE)

        # Forward pass: predict next tokens
        logits = model(src, tgt[:, :-1])  # input: everything except last token
        targets = tgt[:, 1:]              # target: predict next token

        loss = cross_entropy_loss(logits, targets, PAD_IDX)
        losses.append(loss)

        # Dummy gradient step (for now, we’ll add real grads later)
        optimizer.step([np.random.randn(*p.shape) * 0.01 for p in params])

    print(f"Epoch {epoch+1}: avg loss = {np.mean(losses):.4f}")

    # Sanity check translation every epoch
    src_text = "The book is on the table."
    src_ids = tokenizer_src.encode(src_text, max_length=32, truncation=True, padding="max_length", return_tensors="np")
    output_tokens = greedy_decode(model, src_ids, tokenizer_tgt)
    translation = tokenizer_tgt.batch_decode(output_tokens, skip_special_tokens=True)
    print("Sample translation:", translation[0])
