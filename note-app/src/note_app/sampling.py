"""Sampling shared by the Python and browser runtimes."""

import hashlib

DEFAULT_SEED = 337130
SAMPLER = "xorshift32-v1"


def path_seed(seed, score_id, window_id, path_id):
    material = f"{seed}:{score_id}:{window_id}:{path_id}".encode()
    return int.from_bytes(hashlib.sha256(material).digest()[:4], "big") or 1


def uniform_draws(state):
    while True:
        state ^= (state << 13) & 0xFFFFFFFF
        state ^= state >> 17
        state ^= (state << 5) & 0xFFFFFFFF
        yield state / 4294967296
