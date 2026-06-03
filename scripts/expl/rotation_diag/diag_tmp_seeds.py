"""Check multiple seeds: does rotation fit hts=8 at SOME seed?"""
import sys
import jax.numpy as jnp
import numpy as np
from jax import random

sys.path.insert(0, "/var/home/tim/projects/bartz-ref/src")
from bartz.mcmcstep._rotate import _rotate_general_path

hts = 8
tmp_hts = 16
var = np.zeros(tmp_hts, dtype=np.uint8)
split = np.zeros(tmp_hts, dtype=np.uint8)
var[1] = 2; split[1] = 5
var[2] = 3; split[2] = 3
var[3] = 1; split[3] = 4
var[6] = 2; split[6] = 3

print("Pre:")
print(f"  split: {split.tolist()}")

print()
print("seed | allowed | fits_in_hts | post split overflow (pos 8..15)")
for s in range(16):
    key = random.key(s)
    g_var, g_split, g_lr, g_allowed = _rotate_general_path(
        jnp.asarray(var), jnp.asarray(split), jnp.int32(2), tmp_hts, key
    )
    overflow = np.asarray(g_split)[hts:].tolist()
    fits = all(x == 0 for x in overflow)
    print(f"  {s:2d}  |   {int(bool(g_allowed))}   |    {int(fits)}      | {overflow}")
