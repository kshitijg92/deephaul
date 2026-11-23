from hashlib import sha256

import numpy as np

COMPONENT = {"rules": 1, "terrain": 2, "keel": 3, "air": 4, "vein": 5, "ore": 6,
             "hazard": 7, "scan_noise": 8, "policy": 9, "province": 10}
MASK64 = (1 << 64) - 1


def stream(seed: int, comp: str, attempt: int = 0) -> np.random.Generator:
    if not 0 <= seed <= MASK64:
        raise ValueError("seed must fit uint64")
    words = [seed & 0xffffffff, COMPONENT[comp], attempt, seed >> 32]
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(words)))


def draw(rng: np.random.Generator, lo: int, hi: int) -> int:
    return int(rng.integers(lo, hi, endpoint=True, dtype=np.int64))


def draw_array(rng: np.random.Generator, lo: int, hi: int, shape) -> np.ndarray:
    return rng.integers(lo, hi, size=shape, endpoint=True, dtype=np.int64)


def splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK64
    return x ^ (x >> 31)


def heldout_seed(salt: bytes, k: int) -> int:
    if len(salt) != 32:
        raise ValueError("expected a 32-byte salt")
    return int.from_bytes(sha256(salt + b"heldout" + k.to_bytes(4, "big")).digest()[:8], "big")


def salt_commitment(salt: bytes) -> str:
    if len(salt) != 32:
        raise ValueError("expected a 32-byte salt")
    return "sha256:" + sha256(salt).hexdigest()


def seed_commitment(seed: int) -> str:
    return "sha256:" + sha256(seed.to_bytes(8, "big")).hexdigest()
