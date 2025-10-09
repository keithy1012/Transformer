from utils import get_position_encoding
import numpy as np
from Embedding import Embedding
from DecoderLayer import DecoderLayer
D_MODEL = 64
NUM_HEADS = 4
D_FF = 256
NUM_LAYERS = 2
SRC_VOCAB = 1000
TGT_VOCAB = 1000
MAX_LEN = 128
PAD = 0

class Decoder:
    def __init__(self, vocab, d_model, num_layers, num_heads, d_ff, max_len):
        self.embedding = Embedding(vocab, d_model)
        self.layers = [DecoderLayer(d_model, num_heads, d_ff) for _ in range(num_layers)]
        self.pos_enc = get_position_encoding(d_model=d_model, max_len=max_len)
        
    def __call__(self, x, enc_out, look_ahead_mask, padding_mask):
        seq_len = x.shape[1]
        x = self.embedding(x) * np.sqrt(D_MODEL) + self.pos_enc[:seq_len]
        for layer in self.layers:
            x = layer(x, enc_out, look_ahead_mask, padding_mask)
        return x