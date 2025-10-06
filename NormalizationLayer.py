import numpy as np

class NormalizationLayer:
    def __init__(self, dim, eps=1e-6):
        self.eps = eps
        self.gamma = np.ones((dim,), np.float32)
        self.beta = np.zeros((dim,), np.float32)
    def __call__(self, x):
        mu = x.mean(axis=-1, keepdims=True)
        var = ((x - mu)**2).mean(axis=-1, keepdims=True)
        x_hat = (x - mu) / np.sqrt(var + self.eps)
        return self.gamma * x_hat + self.beta
