from utils import glorot_uniform, softmax
import numpy as np

class MultiHeadAttention:
    def __init__(self, d_model, num_heads):
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.Wq = glorot_uniform((d_model, d_model))
        self.Wk = glorot_uniform((d_model, d_model))
        self.Wv = glorot_uniform((d_model, d_model))
        self.Wo = glorot_uniform((d_model, d_model))
    
    def split_heads(self, x):
        B, S, D = x.shape
        x = x.reshape(B, S, self.num_heads, self.d_k)
        return x.transpose(0, 2, 1, 3)
    
    def combine_heads(self, x):
        B, H, S, D = x.shape
        return x.transpose(0, 2, 1, 3).reshape(B, S, H * D)
    
    def scaled_dot_product_attention(self, Q, K, V, mask=None):
        d_k = Q.shape[-1]
        scores = np.matmul(Q, K.transpose(0, 1, 3, 2)) / np.sqrt(d_k)
        if mask is not None:
            # ensure mask broadcastable to (B, 1, S, S)
            while mask.ndim < scores.ndim:
                mask = mask[:, None, ...]
            scores = np.where(mask == 0, -1e9, scores)
        attn = softmax(scores, axis=-1)
        out = np.matmul(attn, V)
        return out, attn

    def __call__(self, q, k, v, mask=None):
        Q = q @ self.Wq
        K = k @ self.Wk
        V = v @ self.Wv
        Qh, Kh, Vh = map(self.split_heads, (Q, K, V))
        out, attn = self.scaled_dot_product_attention(Qh, Kh, Vh, mask)
        combined = self.combine_heads(out)
        return combined @ self.Wo, attn
