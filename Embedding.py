import numpy as np

class Embedding:
    def __init__(self, vocab, d_model):
        self.W = (np.random.randn(vocab, d_model).astype(np.float32) * (d_model ** -0.5))
    def __call__(self, idx):
        return self.W[idx]