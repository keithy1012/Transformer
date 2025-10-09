from MultiHeadAttention import MultiHeadAttention
from FeedForward import FeedForward
from NormalizationLayer import NormalizationLayer
class EncoderLayer:
    def __init__(self, d_model, num_heads, d_ff):
        self.mha = MultiHeadAttention(d_model, num_heads)
        self.ffn = FeedForward(d_model, d_ff)
        self.norm1 = NormalizationLayer(d_model)
        self.norm2 = NormalizationLayer(d_model)

    def __call__(self, x, mask):
        attention_output, _ = self.mha(x, x, x, mask)
        x = self.norm1(x + attention_output)
        ffn_output = self.ffn(x)
        return self.norm2(x + ffn_output)