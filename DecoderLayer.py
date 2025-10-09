from MultiHeadAttention import MultiHeadAttention
from FeedForward import FeedForward
from NormalizationLayer import NormalizationLayer
class DecoderLayer:
    def __init__(self, d_model, num_heads, d_ff):
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.cross_attn = MultiHeadAttention(d_model, num_heads)
        self.ffn = FeedForward(d_model, d_ff)
        self.norm1 = NormalizationLayer(d_model)
        self.norm2 = NormalizationLayer(d_model)
        self.norm3 = NormalizationLayer(d_model)
    def __call__(self, x, enc_out, look_ahead_mask, padding_mask):
        self_attn, _ = self.self_attn(x, x, x, look_ahead_mask)
        x = self.norm1(x + self_attn)
        cross_attn, _ = self.cross_attn(x, enc_out, enc_out, padding_mask)
        x = self.norm2(x + cross_attn)
        ffn_out = self.ffn(x)
        return self.norm3(x + ffn_out)
