"""On the high-nways fixture: inspect the rotation OUTPUT in tmp_hts=64,
before the fits_in_hts truncation. Show exactly where internals end up
and why hts=32 can't represent the result.
"""
from __future__ import annotations

import sys
import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "/var/home/tim/projects/bartz-ref/src")
from bartz.mcmcstep._rotate import (
    _rotate_general_path,
    _rotate_same_var_path,
)

HTS = 32
TMP_HTS = 64
P = 4

# Fixture found by /tmp/diag_type4.py search
var = np.zeros(HTS, dtype=np.uint8)
split = np.zeros(HTS, dtype=np.uint8)
internals = [(1, 9, 1), (2, 8, 2), (1, 3, 3), (4, 2, 4), (2, 7, 6),
             (3, 2, 9), (4, 8, 12), (1, 8, 13), (2, 7, 24), (3, 1, 25),
             (2, 5, 26)]
for v, c, idx in internals:
    var[idx] = v
    split[idx] = c
pivot = 2

print(f"Fixture (pre-rotation):")
print(f"  internals (pos: rule):")
for i in range(1, HTS):
    if split[i]:
        print(f"    pos {i:>2} ({'L' if i&1==0 else 'R'} depth {int(np.log2(i))}): v={var[i]} c={split[i]}")
print(f"  pivot={pivot}, parent={pivot//2}")
print(f"  v_p,c_p = ({var[pivot//2]},{split[pivot//2]})")
print(f"  v_i,c_i = ({var[pivot]},{split[pivot]})")

# Pad to tmp_hts
pad_v = np.zeros(TMP_HTS - HTS, dtype=np.uint8)
pad_s = np.zeros(TMP_HTS - HTS, dtype=np.uint8)
var_tmp = np.concatenate([var, pad_v])
split_tmp = np.concatenate([split, pad_s])

# Run rotation in tmp_hts=64
key = jax.random.key(0)
g_var, g_split, g_lr, g_allowed = _rotate_general_path(
    jnp.asarray(var_tmp), jnp.asarray(split_tmp),
    jnp.int32(pivot), TMP_HTS, key,
)
g_var_np = np.asarray(g_var)
g_split_np = np.asarray(g_split)

print(f"\n=== POST-ROTATION in tmp_hts={TMP_HTS} (general path, seed=0) ===")
print(f"  general_path_allowed={bool(g_allowed)}, lr={float(g_lr):+.4f}")
print(f"  internals:")
in_hts = 0
out_hts = 0
for i in range(1, TMP_HTS):
    if g_split_np[i]:
        in_range = "in_hts " if i < HTS else "BEYOND "
        if i < HTS:
            in_hts += 1
        else:
            out_hts += 1
        print(f"    pos {i:>2} ({in_range} depth {int(np.log2(i))}): v={int(g_var_np[i])} c={int(g_split_np[i])}")

print(f"\n  internals within hts=32: {in_hts}")
print(f"  internals beyond hts=32:  {out_hts}")
print(f"  fits_in_hts = {out_hts == 0}")

# Try a few more seeds
print("\n\n=== Same check, multiple seeds ===")
for s in range(10):
    key = jax.random.key(s)
    g_var, g_split, g_lr, g_allowed = _rotate_general_path(
        jnp.asarray(var_tmp), jnp.asarray(split_tmp),
        jnp.int32(pivot), TMP_HTS, key,
    )
    g_split_np = np.asarray(g_split)
    in_hts = int((g_split_np[1:HTS] != 0).sum())
    out_hts = int((g_split_np[HTS:] != 0).sum())
    overflow_positions = [i for i in range(HTS, TMP_HTS) if g_split_np[i]]
    print(f"  seed={s}: allowed={bool(g_allowed)}, "
          f"internals_in_hts={in_hts}, internals_beyond_hts={out_hts}, "
          f"overflow_pos={overflow_positions}")
