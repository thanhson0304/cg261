import hashlib
import random

import numpy as np

seed = 42


def stream_seed(stream_name):
    digest = hashlib.sha256(f"{seed}:{stream_name}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def scene_random(scene_index, scene_attempt):
    return random.Random(stream_seed(f"scene:{scene_index}:{scene_attempt}"))


def texture_random(texture_name):
    return np.random.default_rng(stream_seed(f"texture:{texture_name}"))
