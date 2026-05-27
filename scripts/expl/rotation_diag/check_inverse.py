import jax.numpy as jnp
import itertools
import numpy as np
from bartz.mcmcstep._rotate import _rotate_at_pivot

hts = 8
max_node = hts - 1
def is_valid(topo):
    if topo[1] == 0: return False
    for i in range(1, hts):
        if topo[i] == 0:
            lc, rc = 2*i, 2*i+1
            if lc <= max_node and topo[lc] != 0: return False
            if rc <= max_node and topo[rc] != 0: return False
    return True
topos = []
for bits in itertools.product([0,1], repeat=max_node):
    topo = [0] + list(bits)
    if is_valid(topo):
        topos.append(tuple(topo))

def topo_to_trees(topo, p=4, split_val=5):
    hts = len(topo)
    var_tree = np.zeros(hts, dtype=np.uint8)
    split_tree = np.zeros(hts, dtype=np.uint8)
    var_cycle = itertools.cycle(range(1, p + 1))
    for i in range(1, hts):
        if topo[i] == 1:
            var_tree[i] = next(var_cycle)
            split_tree[i] = split_val
    return jnp.array(var_tree), jnp.array(split_tree)

max_split = jnp.full(4, 10, dtype=jnp.uint8)
target = [(1,3), (2,3), (5,2), (7,2)]
for ti, p in target:
    t = topos[ti]
    var_tree, split_tree = topo_to_trees(t)
    new_var, new_split, log_ratio, allowed, _ = _rotate_at_pivot(var_tree, split_tree, p, max_split)
    new_var2, new_split2, log_inv, allowed_inv, _ = _rotate_at_pivot(new_var, new_split, p, max_split)
    is_inverse = jnp.array_equal(new_var2, var_tree) and jnp.array_equal(new_split2, split_tree)
    print(f'topo {ti} pivot {p}:')
    print(f'  T   var={np.array(var_tree)} split={np.array(split_tree)}')
    print(f'  T-prime  var={np.array(new_var)} split={np.array(new_split)}')
    print(f'  T-dprime var={np.array(new_var2)} split={np.array(new_split2)}')
    print(f'  T-dprime==T? {is_inverse}')
    print(f'  fwd={float(log_ratio):.6f}, inv={float(log_inv):.6f}, sum={float(log_ratio)+float(log_inv):.6f}')
    print()
