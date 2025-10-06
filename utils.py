import numpy as np
from transformers import BertModel

D_MODEL = 64
MAX_LEN = 128

# Uses pretrained Bert model's positional encoding dataset
def get_position_encoding(model_name = "bert-base-uncased", d_model = D_MODEL, max_len = MAX_LEN):
    model = BertModel.from_pretrained(model_name)
    position_embedding = model.embeddings.position_embeddings.weight.detach().numpy()
    position_embedding = position_embedding[:max_len, :d_model]
    return position_embedding.astype(np.float32)


def glorot_uniform(shape):
    fan_in, fan_out = shape
    limit = np.sqrt(6/(fan_in + fan_out))
    return np.random.uniform(-limit, limit, size=shape).astype(np.float32)

def softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)