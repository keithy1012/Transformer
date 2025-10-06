# Building my own transformer architecture!
import numpy as np
from utils import glorot_uniform, softmax
import Encoder
import Decoder
import Linear
D_MODEL = 64
NUM_HEADS = 4
D_FF = 256
NUM_LAYERS = 2
SRC_VOCAB = 1000
TGT_VOCAB = 1000
MAX_LEN = 128
PAD = 0

np.random.seed(42)

def create_padding_mask(seq, pad_idx=0):
    return (seq == pad_idx)[:, None, None, :]

def create_look_ahead_mask(size):
    return np.triu(np.ones((size, size), dtype=np.bool_), k=1)

class Transformer:
    def __init__(self):
        self.encoder = Encoder(SRC_VOCAB, D_MODEL, NUM_LAYERS, NUM_HEADS, D_FF, MAX_LEN)
        self.decoder = Decoder(TGT_VOCAB, D_MODEL, NUM_LAYERS, NUM_HEADS, D_FF, MAX_LEN)
        self.final_linear = Linear(D_MODEL, TGT_VOCAB)
    
    def __call__(self, src, tgt):
        src_mask = create_padding_mask(src)
        tgt_pad_mask = create_padding_mask(tgt)
        look_ahead = create_look_ahead_mask(tgt.shape[1])
        combined_mask = np.logical_or(tgt_pad_mask, look_ahead[None, None, :, :])
        
        enc_out = self.encoder(src, src_mask)
        dec_out = self.decoder(tgt, enc_out, combined_mask, src_mask)
        logits = self.final_linear(dec_out)
        return logits