"""Debug why the 2×tmp-heap rotation rejects a fixture that should fit."""
import sys
import jax.numpy as jnp
import numpy as np
from jax import random

sys.path.insert(0, "/var/home/tim/projects/bartz-ref/src")

from bartz.mcmcstep._rotate import (
    _rotate_general_path,
    _rotate_same_var_path,
)

# d=4, pivot_depth=2, sibling_k=1 fixture from the test
# Path: depth 1=root, depth 2=parent of pivot. Pivot at pos 2 (depth 2).
# Sibling at pos 3 (depth 2) with substructure k=1.
hts = 8
tmp_hts = 16

var = np.zeros(hts, dtype=np.uint8)
split = np.zeros(hts, dtype=np.uint8)
# Build path 1 -> pivot=2
var[1] = 2; split[1] = 5  # root
# Pivot at pos 2
var[2] = 3; split[2] = 3  # pivot, different var from parent (root)
# Sibling at pos 3, INTERNAL with leaf children (k=1)
var[3] = 1; split[3] = 4
var[6] = 2; split[6] = 3  # sibling.left, internal-with-leaf-children

# Pad to tmp_hts
pad_zeros_var = np.zeros(tmp_hts - hts, dtype=np.uint8)
pad_zeros_split = np.zeros(tmp_hts - hts, dtype=np.uint8)
var_tmp = np.concatenate([var, pad_zeros_var])
split_tmp = np.concatenate([split, pad_zeros_split])

print("Pre (in tmp_hts=16):")
print(f"  var:   {var_tmp.tolist()}")
print(f"  split: {split_tmp.tolist()}")

pivot = jnp.int32(2)
key = random.key(0)

# Run general path at tmp_hts
g_var, g_split, g_lr, g_allowed = _rotate_general_path(
    jnp.asarray(var_tmp), jnp.asarray(split_tmp), pivot, tmp_hts, key
)
print(f"\ngeneral_path tmp_hts={tmp_hts}: allowed={bool(g_allowed)}, lr={float(g_lr):+.4f}")
print(f"  var:   {np.asarray(g_var).tolist()}")
print(f"  split: {np.asarray(g_split).tolist()}")

# Check fits_in_hts: positions hts..tmp_hts-1 all leaves?
fits = bool(jnp.all(jnp.asarray(g_split)[hts:] == 0))
print(f"\nfits_in_hts check (positions {hts}..{tmp_hts-1} all leaves): {fits}")
print(f"  split[hts..tmp_hts-1] = {np.asarray(g_split)[hts:].tolist()}")
