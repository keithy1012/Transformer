import numpy as np
from utils import glorot_uniform

class FeedForward:
    def __init__(self, d_model, d_ff):
        self.W1 = glorot_uniform((d_model, d_ff))
        self.b1 = np.zeros((d_ff,), dtype=np.float32)
        self.W2 = glorot_uniform((d_ff, d_model))
        self.b2 = np.zeros((d_model,), dtype=np.float32)
    def __call__(self, x):
        h = np.maximum(0, x @ self.W1 + self.b1)
        return h @ self.W2 + self.b2
