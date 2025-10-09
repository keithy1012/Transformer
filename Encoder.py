from utils import get_position_encoding
import numpy as np
from Embedding import Embedding
from EncoderLayer import EncoderLayer
D_MODEL = 64

class Encoder:
    def __init__(self, vocab, d_model, num_layers, num_heads, d_ff, max_len):
        print(vocab)
        print(d_model)
        self.embedding = Embedding(vocab, d_model)
        self.layers = [EncoderLayer(d_model, num_heads, d_ff) for _ in range(num_layers)]
        self.pos_enc = get_position_encoding(d_model=d_model, max_len=max_len)
    def __call__(self, x, mask):
        seq_len = x.shape[1]
        x = self.embedding(x) * np.sqrt(D_MODEL) + self.pos_enc[:seq_len]
        for layer in self.layers:
            x = layer(x, mask)
        return x