import hashlib
import numpy as np

def hash_account(account):
    return hashlib.sha256(str(account).encode()).hexdigest()

def apply_differential_privacy(amount, epsilon=0.5):
    noise = np.random.laplace(0, 1/epsilon)
    return amount + noise
