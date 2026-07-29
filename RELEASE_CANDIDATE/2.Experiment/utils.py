import random
import numpy as np
import torch
import pandas as pd

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

class RunningMeanStd:
    def __init__(self, shape):
        self.n = 0
        self.mean = np.zeros(shape, dtype=np.float32)
        self.var = np.ones(shape, dtype=np.float32)

    def update(self, x):
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        count = x.shape[0]
        delta = batch_mean - self.mean
        total = self.n + count
        new_mean = self.mean + delta * count / total
        m_a = self.var * self.n
        m_b = batch_var * count
        M2 = m_a + m_b + np.square(delta) * self.n * count / total
        self.mean = new_mean
        self.var = M2 / total
        self.n = total

    def normalize(self, x):
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -10.0, 10.0)

    def state_dict(self):
        return {
            "n": int(self.n),
            "mean": np.asarray(self.mean, dtype=np.float32),
            "var": np.asarray(self.var, dtype=np.float32),
        }

    def load_state_dict(self, state):
        self.n = int(state.get("n", 0))
        self.mean = np.asarray(state.get("mean", self.mean), dtype=np.float32)
        self.var = np.asarray(state.get("var", self.var), dtype=np.float32)

def angle_wrap(x: float) -> float:
    import numpy as np
    return (x + np.pi) % (2 * np.pi) - np.pi

def save_csv(rows, path):
    pd.DataFrame(rows).to_csv(path, index=False, encoding='utf-8-sig')
