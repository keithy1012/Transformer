from utils import glorot_uniform
import numpy as np

class Linear:
    def __init__(self, in_deg, out_deg):
        self.W = glorot_uniform((in_deg, out_deg))
        self.b = np.zeros((out_deg, ), dtype=np.float32)
    def __call__(self, x):
        return x @ self.W + self.b