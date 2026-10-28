import random

import numpy as np

SEED = 42


def set_seed(seed=SEED):
    """Fix Python, NumPy, and (if installed) PyTorch seeds as the course requires."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
