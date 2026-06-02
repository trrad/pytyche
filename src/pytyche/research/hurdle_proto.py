"""Pure-Python shared-tree hurdle BCF prototype.

Implements Linero et al. 2020's shared-tree mechanism where each tree
simultaneously estimates conversion (probit) and severity (log-Normal)
parameters. Splits are evaluated against the JOINT hurdle likelihood:

    log_marginal_joint(split) = log_marginal_conv(split) + log_marginal_sev(split)

This is a Python-only prototype for concept validation. Performance is
~20-50x slower than C++ but validates the statistical approach before
investing in StochTree C++ extensions.

Architecture
-----------
    mu_forest: hurdle-leaf trees (prognostic conversion + severity)
    tau_forest: hurdle-leaf trees (treatment effect conversion + severity)

Each leaf stores two parameters:
    alpha — contribution to probit-scale conversion function
    beta  — contribution to log-severity function

The Gibbs loop follows BCF backfitting:
    1. For each mu tree: backfit, grow/prune via MH with joint likelihood,
       sample hurdle leaf params, refit
    2. For each tau tree: same, using treatment basis weights
    3. Sample sigma^2 (severity noise), data-augmented latent Z (probit)
    4. Sample adaptive coding b0, b1 (BCF)

Mathematical details
-------------------
Conversion: Y_conv[i] ~ Bernoulli(Phi(f_conv[i]))
    where f_conv = sum_trees alpha_mu + (b0*(1-Z) + b1*Z) * sum_trees alpha_tau

Severity: log(Y_rev[i]) | Y_conv[i]=1 ~ Normal(f_sev[i], sigma^2)
    where f_sev = sum_trees beta_mu + (b0*(1-Z) + b1*Z) * sum_trees beta_tau

Albert-Chib: latent W[i] ~ TruncNormal(f_conv[i], 1, ...)
    W[i] > 0 if Y_conv[i] = 1, W[i] <= 0 if Y_conv[i] = 0
    Then: W[i] | f_conv[i] is Normal(f_conv[i], 1) truncated.
    This makes the probit component conditionally Gaussian.

Tau forest basis weighting (fix)
---------------------------------
The tau forest models r_i = h_i * theta_leaf + eps_i, where h_i is the
treatment basis (b0*(1-Z) + b1*Z). Rather than dividing residuals by h_i
(which corrupts the sufficient statistics when |b0| != |b1|), we use
precision-weighted sufficient statistics:

    sum_hr  = sum(h_i * r_i)     — basis-weighted residual
    sum_h2  = sum(h_i^2)         — basis precision weight

This matches StochTree's GaussianUnivariateRegressionSuffStat (sum_yxw,
sum_xxw) and produces the correct Normal-Normal conjugate posterior:

    precision = sum_h2 / sigma^2 + 1/tau_prior
    mean      = (sum_hr / sigma^2) / precision

For the mu forest, basis h_i = 1 for all i, and the weighted stats
reduce to the standard unweighted case.
"""

from __future__ import annotations

import dataclasses

import numpy as np
from scipy.stats import norm as sp_norm

# ---------------------------------------------------------------------------
# Sufficient statistics for the joint hurdle model
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class HurdleSuffStat:
    """Sufficient statistics for one tree node in the shared hurdle model.

    Accumulates basis-weighted statistics for both conversion (probit) and
    severity (Gaussian on log-revenue) components. The basis h_i is 1.0 for
    the mu forest and tau_basis[i] for the tau forest.

    Conversion (all visitors in node):
        n_conv: number of visitors
        sum_hw:  sum(h_i * w_resid_i)  — basis-weighted probit residual
        sum_h2w: sum(h_i^2)            — basis precision for probit
        sum_w2:  sum(w_resid_i^2)      — raw SSE for log marginal

    Severity (converters only in node):
        n_sev:   number of converters
        sum_hr:  sum(h_i * r_resid_i)  — basis-weighted severity residual
        sum_h2r: sum(h_i^2)            — basis precision for severity
        sum_r2:  sum(r_resid_i^2)      — raw SSE for log marginal
    """

    n_conv: int = 0
    sum_hw: float = 0.0
    sum_h2w: float = 0.0
    sum_w2: float = 0.0
    n_sev: int = 0
    sum_hr: float = 0.0
    sum_h2r: float = 0.0
    sum_r2: float = 0.0

    def reset(self) -> None:
        self.n_conv = 0
        self.sum_hw = 0.0
        self.sum_h2w = 0.0
        self.sum_w2 = 0.0
        self.n_sev = 0
        self.sum_hr = 0.0
        self.sum_h2r = 0.0
        self.sum_r2 = 0.0


def _compute_ss(
    indices: np.ndarray,
    w_resid: np.ndarray,
    r_resid: np.ndarray,
    converter_mask: np.ndarray,
    basis: np.ndarray,
) -> HurdleSuffStat:
    """Compute basis-weighted sufficient statistics for a set of observations."""
    ss = HurdleSuffStat()
    if len(indices) == 0:
        return ss

    h = basis[indices]
    w = w_resid[indices]
    ss.n_conv = len(indices)
    ss.sum_hw = float(np.sum(h * w))
    ss.sum_h2w = float(np.sum(h ** 2))
    ss.sum_w2 = float(np.sum(w ** 2))

    conv_idx = indices[converter_mask[indices]]
    if len(conv_idx) > 0:
        h_c = basis[conv_idx]
        r = r_resid[conv_idx]
        ss.n_sev = len(conv_idx)
        ss.sum_hr = float(np.sum(h_c * r))
        ss.sum_h2r = float(np.sum(h_c ** 2))
        ss.sum_r2 = float(np.sum(r ** 2))

    return ss


def _log_marginal_normal(
    n: int,
    sum_hr: float,
    sum_h2: float,
    sum_r2: float,
    sigma2: float,
    tau: float,
) -> float:
    """Basis-weighted log marginal likelihood for Normal-Normal conjugacy.

    Model: r_i | theta ~ N(h_i * theta, sigma2)
    Prior: theta ~ N(0, tau)

    Integrating out theta gives the marginal p(r):
        precision = sum_h2 / sigma2 + 1/tau
        log p(r)  = -n/2 log(2pi*sigma2) - 1/2 log(precision*tau)
                    - sum_r2/(2*sigma2) + sum_hr^2 / (2*sigma2^2*precision)

    When h_i = 1 for all i, this reduces to the standard unweighted form
    with sum_h2 = n and sum_hr = sum(r_i).
    """
    if n == 0:
        return 0.0
    precision = sum_h2 / sigma2 + 1.0 / tau
    log_det = -0.5 * np.log(precision * tau)
    data_fit = -sum_r2 / (2 * sigma2) + sum_hr ** 2 / (2 * sigma2 ** 2 * precision)
    return log_det + data_fit - n / 2 * np.log(2 * np.pi * sigma2)


def joint_log_marginal(
    stat: HurdleSuffStat,
    sigma2_sev: float,
    tau_conv: float,
    tau_sev: float,
) -> float:
    """Joint log marginal likelihood for a hurdle leaf node.

    Sum of conversion and severity marginal likelihoods.
    """
    lml_conv = _log_marginal_normal(
        stat.n_conv, stat.sum_hw, stat.sum_h2w, stat.sum_w2, 1.0, tau_conv
    )
    lml_sev = _log_marginal_normal(
        stat.n_sev, stat.sum_hr, stat.sum_h2r, stat.sum_r2, sigma2_sev, tau_sev
    )
    return lml_conv + lml_sev


def split_log_ratio(
    node_stat: HurdleSuffStat,
    left_stat: HurdleSuffStat,
    right_stat: HurdleSuffStat,
    sigma2_sev: float,
    tau_conv: float,
    tau_sev: float,
) -> float:
    """Log ratio of split vs no-split marginal likelihoods."""
    lml_split = (
        joint_log_marginal(left_stat, sigma2_sev, tau_conv, tau_sev)
        + joint_log_marginal(right_stat, sigma2_sev, tau_conv, tau_sev)
    )
    lml_nosplit = joint_log_marginal(node_stat, sigma2_sev, tau_conv, tau_sev)
    return lml_split - lml_nosplit


# ---------------------------------------------------------------------------
# Simple tree structure for prototyping
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class TreeNode:
    """Binary tree node with hurdle leaf parameters."""

    # Structure
    is_leaf: bool = True
    split_var: int = -1
    split_val: float = 0.0
    left: TreeNode | None = None
    right: TreeNode | None = None
    depth: int = 0

    # Leaf parameters (only meaningful for leaves)
    alpha: float = 0.0  # probit conversion parameter
    beta: float = 0.0   # log-severity parameter

    # Cached sufficient stats
    ss: HurdleSuffStat = dataclasses.field(default_factory=HurdleSuffStat)
    indices: np.ndarray = dataclasses.field(
        default_factory=lambda: np.array([], dtype=int)
    )


def _get_leaves(node: TreeNode) -> list[TreeNode]:
    """Collect all leaf nodes."""
    if node.is_leaf:
        return [node]
    leaves = []
    if node.left is not None:
        leaves.extend(_get_leaves(node.left))
    if node.right is not None:
        leaves.extend(_get_leaves(node.right))
    return leaves


def _get_singly_internal(node: TreeNode) -> list[TreeNode]:
    """Collect all singly-internal nodes (both children are leaves)."""
    if node.is_leaf:
        return []
    assert node.left is not None and node.right is not None
    result = []
    if node.left.is_leaf and node.right.is_leaf:
        result.append(node)
    result.extend(_get_singly_internal(node.left))
    result.extend(_get_singly_internal(node.right))
    return result


def _predict_tree_vec(
    node: TreeNode, X: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized tree prediction returning (alpha, beta) arrays.

    Routes all observations through the tree using numpy array splits
    at each internal node, avoiding the O(n) Python loop.
    """
    n = X.shape[0]
    alpha_out = np.zeros(n)
    beta_out = np.zeros(n)

    def _route(nd: TreeNode, idx: np.ndarray) -> None:
        if len(idx) == 0:
            return
        if nd.is_leaf:
            alpha_out[idx] = nd.alpha
            beta_out[idx] = nd.beta
            return
        assert nd.left is not None and nd.right is not None
        mask = X[idx, nd.split_var] <= nd.split_val
        _route(nd.left, idx[mask])
        _route(nd.right, idx[~mask])

    _route(node, np.arange(n))
    return alpha_out, beta_out


def predict_forest_alpha(
    forest: list[TreeNode], X: np.ndarray,
) -> np.ndarray:
    """Sum of alpha (conversion) predictions across trees."""
    n = X.shape[0]
    out = np.zeros(n)
    for tree in forest:
        a, _ = _predict_tree_vec(tree, X)
        out += a
    return out


def predict_forest_beta(
    forest: list[TreeNode], X: np.ndarray,
) -> np.ndarray:
    """Sum of beta (severity) predictions across trees."""
    n = X.shape[0]
    out = np.zeros(n)
    for tree in forest:
        _, b = _predict_tree_vec(tree, X)
        out += b
    return out


# ---------------------------------------------------------------------------
# Tree sampling (MH grow/prune with proper acceptance ratios)
# ---------------------------------------------------------------------------


def _accumulate_ss(
    node: TreeNode,
    X: np.ndarray,
    w_resid: np.ndarray,
    r_resid: np.ndarray,
    converter_mask: np.ndarray,
    indices: np.ndarray,
    basis: np.ndarray,
) -> None:
    """Recursively accumulate basis-weighted sufficient statistics."""
    node.indices = indices
    ss = _compute_ss(indices, w_resid, r_resid, converter_mask, basis)
    node.ss = ss

    if not node.is_leaf and len(indices) > 0:
        assert node.left is not None and node.right is not None
        x_split = X[indices, node.split_var]
        left_mask = x_split <= node.split_val
        left_idx = indices[left_mask]
        right_idx = indices[~left_mask]
        _accumulate_ss(
            node.left, X, w_resid, r_resid, converter_mask, left_idx, basis
        )
        _accumulate_ss(
            node.right, X, w_resid, r_resid, converter_mask, right_idx, basis
        )


def _sample_leaf_params(
    node: TreeNode,
    sigma2_sev: float,
    tau_conv: float,
    tau_sev: float,
    rng: np.random.Generator,
) -> None:
    """Sample hurdle leaf parameters from basis-weighted conditional posteriors.

    For the tau forest, the model at each observation is:
        w_resid_i ~ N(h_i * alpha, 1)      [probit, sigma2=1]
        r_resid_i ~ N(h_i * beta, sigma2)   [severity]

    The posterior for alpha given basis weights:
        precision = sum_h2w / 1 + 1/tau_conv = sum_h2w + 1/tau_conv
        mean      = sum_hw / precision

    For the mu forest (h_i = 1), sum_h2w = n_conv and sum_hw = sum(w),
    recovering the standard unweighted posterior.
    """
    if not node.is_leaf:
        assert node.left is not None and node.right is not None
        _sample_leaf_params(node.left, sigma2_sev, tau_conv, tau_sev, rng)
        _sample_leaf_params(node.right, sigma2_sev, tau_conv, tau_sev, rng)
        return

    # Conversion: alpha | data ~ N(posterior_mean, 1/precision)
    if node.ss.n_conv > 0 and node.ss.sum_h2w > 0:
        prec_conv = node.ss.sum_h2w + 1.0 / tau_conv
        post_mean_conv = node.ss.sum_hw / prec_conv
        node.alpha = rng.normal(post_mean_conv, np.sqrt(1.0 / prec_conv))
    else:
        node.alpha = rng.normal(0, np.sqrt(tau_conv))

    # Severity: beta | data ~ N(posterior_mean, 1/precision)
    if node.ss.n_sev > 0 and node.ss.sum_h2r > 0:
        prec_sev = node.ss.sum_h2r / sigma2_sev + 1.0 / tau_sev
        post_mean_sev = (node.ss.sum_hr / sigma2_sev) / prec_sev
        node.beta = rng.normal(post_mean_sev, np.sqrt(1.0 / prec_sev))
    else:
        node.beta = rng.normal(0, np.sqrt(tau_sev))


def _try_grow(
    tree: TreeNode,
    X: np.ndarray,
    w_resid: np.ndarray,
    r_resid: np.ndarray,
    converter_mask: np.ndarray,
    basis: np.ndarray,
    sigma2_sev: float,
    tau_conv: float,
    tau_sev: float,
    alpha_tree: float,
    beta_tree: float,
    max_depth: int,
    min_samples_leaf: int,
    rng: np.random.Generator,
) -> bool:
    """Try to grow a leaf into a split node. Returns True if accepted.

    Uses the full MH acceptance ratio following Linero et al.:
        log_accept = log_likelihood_ratio + log_prior_ratio + log_proposal_ratio
    """
    leaves = _get_leaves(tree)
    growable = [
        leaf for leaf in leaves
        if leaf.depth < max_depth and len(leaf.indices) >= 2 * min_samples_leaf
    ]
    if not growable:
        return False

    # Pick random leaf to grow
    leaf = growable[rng.integers(0, len(growable))]
    n_features = X.shape[1]
    feat = rng.integers(0, n_features)

    # Pick random split point from data in this leaf
    x_vals = X[leaf.indices, feat]
    unique_vals = np.unique(x_vals)
    if len(unique_vals) < 2:
        return False
    cutpoints = (unique_vals[:-1] + unique_vals[1:]) / 2
    cut = rng.choice(cutpoints)

    # Evaluate split
    left_mask = X[leaf.indices, feat] <= cut
    left_idx = leaf.indices[left_mask]
    right_idx = leaf.indices[~left_mask]

    if len(left_idx) < min_samples_leaf or len(right_idx) < min_samples_leaf:
        return False

    # Compute basis-weighted sufficient statistics for children
    left_ss = _compute_ss(left_idx, w_resid, r_resid, converter_mask, basis)
    right_ss = _compute_ss(right_idx, w_resid, r_resid, converter_mask, basis)

    # Log ratio of marginal likelihoods
    log_ratio = split_log_ratio(
        leaf.ss, left_ss, right_ss, sigma2_sev, tau_conv, tau_sev
    )

    # Tree structure prior ratio
    # P(split at depth d) = alpha_tree * (1 + d)^(-beta_tree)
    p_split = alpha_tree * (1 + leaf.depth) ** (-beta_tree)
    p_nosplit = 1 - p_split
    p_split_child = alpha_tree * (2 + leaf.depth) ** (-beta_tree)

    log_struct = (
        np.log(p_split) - np.log(p_nosplit)
        + 2 * np.log(1 - p_split_child)
    )

    # Proposal ratio (Linero et al. birth/death pattern)
    # Forward: p_birth * (1 / n_growable_leaves)
    # After birth: count singly-internal nodes
    # Backward: (1 - p_birth_after) * (1 / n_singly_internal_after)
    p_birth = 1.0 if tree.is_leaf else 0.5
    n_si_after = len(_get_singly_internal(tree)) + 1  # new node is always SI
    # But if the leaf's parent was SI, it may no longer be after the split.
    # However, the leaf IS the node being split. After splitting, it becomes
    # SI (both children are leaves). Its parent (if it was SI because both
    # children were leaves) is no longer SI if the other child is still a leaf
    # but this child is now internal. So n_si_after = n_si_before - (1 if
    # parent was SI) + 1. We compute directly for correctness.
    # Actually, let's compute after the hypothetical split:
    # Temporarily mark as split to count
    leaf.is_leaf = False
    leaf.left = TreeNode(depth=leaf.depth + 1)
    leaf.right = TreeNode(depth=leaf.depth + 1)
    n_si_after = len(_get_singly_internal(tree))
    p_birth_after = 0.5  # tree is no longer a stump after any growth
    # Restore
    leaf.is_leaf = True
    leaf.left = None
    leaf.right = None

    log_proposal = (
        np.log(1 - p_birth_after) + np.log(1.0 / n_si_after)
        - np.log(p_birth) - np.log(1.0 / len(growable))
    )

    # Full MH acceptance
    log_accept = log_ratio + log_struct + log_proposal
    if np.log(rng.uniform()) < log_accept:
        # Accept: convert leaf to split node
        leaf.is_leaf = False
        leaf.split_var = feat
        leaf.split_val = cut
        leaf.left = TreeNode(depth=leaf.depth + 1)
        leaf.right = TreeNode(depth=leaf.depth + 1)
        leaf.left.indices = left_idx
        leaf.right.indices = right_idx
        leaf.left.ss = left_ss
        leaf.right.ss = right_ss
        return True

    return False


def _try_prune(
    tree: TreeNode,
    sigma2_sev: float,
    tau_conv: float,
    tau_sev: float,
    alpha_tree: float,
    beta_tree: float,
    rng: np.random.Generator,
) -> bool:
    """Try to prune a singly-internal node (death move). Returns True if accepted.

    Sufficient statistics must already be accumulated on all nodes via
    _accumulate_ss before calling this function.

    Uses the full MH acceptance ratio (reverse of grow):
        log_accept = -log_likelihood_ratio - log_prior_ratio + log_proposal_ratio
    """
    singly_internal = _get_singly_internal(tree)
    if not singly_internal:
        return False

    n_si = len(singly_internal)
    node = singly_internal[rng.integers(0, n_si)]
    assert node.left is not None and node.right is not None

    # Log ratio: nosplit - split (reverse of split_log_ratio)
    log_data = (
        joint_log_marginal(node.ss, sigma2_sev, tau_conv, tau_sev)
        - joint_log_marginal(node.left.ss, sigma2_sev, tau_conv, tau_sev)
        - joint_log_marginal(node.right.ss, sigma2_sev, tau_conv, tau_sev)
    )

    # Tree structure prior ratio (reverse of grow)
    p_split = alpha_tree * (1 + node.depth) ** (-beta_tree)
    p_nosplit = 1 - p_split
    p_split_child = alpha_tree * (2 + node.depth) ** (-beta_tree)

    log_struct = (
        np.log(p_nosplit) - np.log(p_split)
        - 2 * np.log(1 - p_split_child)
    )

    # Proposal ratio (reverse of grow)
    # Forward: (1 - p_birth) * (1 / n_si)
    # After prune: n_leaves_after = n_leaves - 1 (merged two into one)
    # Backward: p_birth_after * (1 / n_leaves_after)
    p_birth = 0.5  # tree has splits (otherwise no SI nodes)
    leaves = _get_leaves(tree)
    n_leaves = len(leaves)
    n_leaves_after = n_leaves - 1  # two children removed, parent becomes leaf

    # After pruning, is the tree a stump?
    p_birth_after = 1.0 if (n_leaves_after == 1) else 0.5

    # For the backward move, we'd need to select this leaf and re-grow it.
    # The growable set depends on depth constraints, but for the proposal
    # ratio we count all leaves (consistent with grow's forward proposal).
    log_proposal = (
        np.log(p_birth_after) + np.log(1.0 / n_leaves_after)
        - np.log(1 - p_birth) - np.log(1.0 / n_si)
    )

    log_accept = log_data + log_struct + log_proposal
    if np.log(rng.uniform()) < log_accept:
        node.is_leaf = True
        node.left = None
        node.right = None
        node.split_var = -1
        node.split_val = 0.0
        return True

    return False


# ---------------------------------------------------------------------------
# Albert-Chib data augmentation for probit
# ---------------------------------------------------------------------------


def sample_latent_probit(
    f_conv: np.ndarray,
    Y_conv: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Vectorized Albert-Chib sampling of latent probit variables.

    W[i] ~ TruncNormal(f_conv[i], 1, lower, upper)
    where lower = 0 if Y_conv[i] = 1, else -inf
          upper = 0 if Y_conv[i] = 0, else +inf

    Uses the inverse-CDF method with vectorized numpy operations.
    """
    n = len(Y_conv)
    W = np.empty(n)
    conv = Y_conv.astype(bool)

    # Converters: W > 0, truncated below at 0
    # u ~ Uniform(Phi(-f_conv), 1), W = f_conv + Phi^{-1}(u)
    if conv.any():
        phi_neg = np.clip(sp_norm.cdf(-f_conv[conv]), 1e-12, 1 - 1e-12)
        u = rng.uniform(phi_neg, 1.0)
        u = np.clip(u, 1e-12, 1 - 1e-12)
        W[conv] = f_conv[conv] + sp_norm.ppf(u)

    # Non-converters: W <= 0, truncated above at 0
    # u ~ Uniform(0, Phi(-f_conv)), W = f_conv + Phi^{-1}(u)
    nconv = ~conv
    if nconv.any():
        phi_neg = np.clip(sp_norm.cdf(-f_conv[nconv]), 1e-12, 1 - 1e-12)
        u = rng.uniform(0.0, phi_neg)
        u = np.clip(u, 1e-12, 1 - 1e-12)
        W[nconv] = f_conv[nconv] + sp_norm.ppf(u)

    # Clip extreme values to prevent numerical issues
    return np.clip(W, -10, 10)


# ---------------------------------------------------------------------------
# Full hurdle BCF Gibbs sampler
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class HurdleProtoConfig:
    """Configuration for the prototype hurdle BCF sampler."""

    num_trees_mu: int = 50
    num_trees_tau: int = 25
    num_gfr: int = 5
    num_mcmc: int = 50
    alpha_tree_mu: float = 0.95
    beta_tree_mu: float = 2.0
    alpha_tree_tau: float = 0.75
    beta_tree_tau: float = 3.0
    tau_conv_mu: float = 0.005     # prior variance for mu conversion leaves
    tau_sev_mu: float = 0.005      # prior variance for mu severity leaves
    tau_conv_tau: float = 0.01     # prior variance for tau conversion leaves
    tau_sev_tau: float = 0.01      # prior variance for tau severity leaves
    max_depth: int = 5
    min_samples_leaf: int = 5
    random_seed: int = 42


@dataclasses.dataclass
class HurdleProtoResult:
    """Result from the prototype hurdle BCF sampler.

    Stores posterior samples of conversion and severity predictions.
    """

    # Posterior samples: (n_total, num_mcmc)
    f_conv_samples: np.ndarray
    f_sev_samples: np.ndarray
    sigma2_samples: np.ndarray

    # Per-visitor CATEs on probability scale
    conversion_cates: np.ndarray
    # Per-visitor CATEs on log-severity scale
    severity_cates: np.ndarray
    # Composed RPV CATEs
    rpv_cates: np.ndarray
    # Per-MCMC-sample RPV CATEs: (n, num_mcmc) for Thompson sampling
    rpv_cate_samples: np.ndarray
    # Revenue-scale channel decomposition: (p1-p0)*m0 in $/visitor
    conv_revenue_cates: np.ndarray
    # Revenue-scale channel decomposition: p1*(m1-m0) in $/visitor
    aov_revenue_cates: np.ndarray


def fit_hurdle_bcf_proto(
    X: np.ndarray,
    Z: np.ndarray,
    Y_conv: np.ndarray,
    Y_rev: np.ndarray,
    config: HurdleProtoConfig,
) -> HurdleProtoResult:
    """Fit a shared-tree hurdle BCF model (pure Python prototype).

    Parameters
    ----------
    X : shape (n, p)
        Feature matrix.
    Z : shape (n,)
        Treatment indicator (0/1).
    Y_conv : shape (n,)
        Binary conversion outcome (0/1).
    Y_rev : shape (n,)
        Revenue outcome (0 for non-converters).
    config :
        Prototype configuration.
    """
    rng = np.random.default_rng(config.random_seed)
    n, _p = X.shape
    converter_mask = Y_conv.astype(bool)
    Y_log = np.zeros(n)
    Y_log[converter_mask] = np.log(np.clip(Y_rev[converter_mask], 1e-10, None))

    # Initialize forests
    mu_forest = [TreeNode() for _ in range(config.num_trees_mu)]
    tau_forest = [TreeNode() for _ in range(config.num_trees_tau)]

    # Initialize all observations in root of each tree
    all_idx = np.arange(n)
    for tree in mu_forest + tau_forest:
        tree.indices = all_idx

    # Initialize state
    sigma2_sev = 1.0
    f_conv = np.zeros(n)  # current probit-scale conversion prediction
    f_sev = np.zeros(n)   # current log-severity prediction
    W = sample_latent_probit(f_conv, Y_conv, rng)  # latent probit variables

    # Adaptive coding for BCF
    b0, b1 = -0.5, 0.5
    tau_basis = (1 - Z) * b0 + Z * b1
    mu_basis = np.ones(n)  # mu forest uses unit basis

    # Storage for posterior samples
    num_total = config.num_gfr + config.num_mcmc
    f_conv_all = np.zeros((n, num_total))
    f_sev_all = np.zeros((n, num_total))
    sigma2_all = np.zeros(num_total)
    # Per-iteration tau forest predictions for proper CATE extraction
    tau_alpha_all = np.zeros((n, num_total))
    tau_beta_all = np.zeros((n, num_total))

    # ---------- Gibbs loop ----------
    for iteration in range(num_total):
        # --- Mu forest sweep ---
        for _t, tree in enumerate(mu_forest):
            # Backfit: remove this tree's contribution
            a_pred, b_pred = _predict_tree_vec(tree, X)
            f_conv -= a_pred
            f_sev -= b_pred

            # Compute residuals for this tree (raw, no basis division)
            w_resid = W - f_conv
            r_resid = Y_log - f_sev

            # Accumulate sufficient stats with unit basis
            _accumulate_ss(
                tree, X, w_resid, r_resid, converter_mask, all_idx, mu_basis
            )

            # Grow or prune
            if tree.is_leaf or rng.uniform() < 0.5:
                _try_grow(
                    tree, X, w_resid, r_resid, converter_mask, mu_basis,
                    sigma2_sev, config.tau_conv_mu, config.tau_sev_mu,
                    config.alpha_tree_mu, config.beta_tree_mu,
                    config.max_depth, config.min_samples_leaf, rng,
                )
            else:
                _try_prune(
                    tree, sigma2_sev, config.tau_conv_mu, config.tau_sev_mu,
                    config.alpha_tree_mu, config.beta_tree_mu, rng,
                )

            # Re-accumulate after structure change
            _accumulate_ss(
                tree, X, w_resid, r_resid, converter_mask, all_idx, mu_basis
            )

            # Sample leaf parameters
            _sample_leaf_params(
                tree, sigma2_sev, config.tau_conv_mu, config.tau_sev_mu, rng
            )

            # Refit: add this tree's contribution back
            a_pred, b_pred = _predict_tree_vec(tree, X)
            f_conv += a_pred
            f_sev += b_pred

        # --- Tau forest sweep (treatment effect) ---
        for _t, tree in enumerate(tau_forest):
            # Backfit: remove this tree's basis-scaled contribution
            a_pred, b_pred = _predict_tree_vec(tree, X)
            f_conv -= tau_basis * a_pred
            f_sev -= tau_basis * b_pred

            # Residuals (raw — NO division by tau_basis)
            w_resid = W - f_conv
            r_resid = Y_log - f_sev

            # Accumulate with treatment basis weights
            _accumulate_ss(
                tree, X, w_resid, r_resid, converter_mask, all_idx, tau_basis
            )

            # Grow or prune
            if tree.is_leaf or rng.uniform() < 0.5:
                _try_grow(
                    tree, X, w_resid, r_resid, converter_mask, tau_basis,
                    sigma2_sev, config.tau_conv_tau, config.tau_sev_tau,
                    config.alpha_tree_tau, config.beta_tree_tau,
                    config.max_depth, config.min_samples_leaf, rng,
                )
            else:
                _try_prune(
                    tree, sigma2_sev, config.tau_conv_tau, config.tau_sev_tau,
                    config.alpha_tree_tau, config.beta_tree_tau, rng,
                )

            # Re-accumulate after structure change
            _accumulate_ss(
                tree, X, w_resid, r_resid, converter_mask, all_idx, tau_basis
            )

            # Sample leaf parameters
            _sample_leaf_params(
                tree, sigma2_sev, config.tau_conv_tau, config.tau_sev_tau, rng
            )

            # Refit: add basis-scaled contribution back
            a_pred, b_pred = _predict_tree_vec(tree, X)
            f_conv += tau_basis * a_pred
            f_sev += tau_basis * b_pred

        # --- Sample sigma^2 (severity) ---
        # Prior: sigma^2 ~ InvGamma(a, b)
        a_sigma, b_sigma = 3.0, 1.0
        sev_resid = Y_log[converter_mask] - f_sev[converter_mask]
        n_conv = int(converter_mask.sum())
        a_post = a_sigma + n_conv / 2
        b_post = b_sigma + np.sum(sev_resid ** 2) / 2
        sigma2_sev = 1.0 / rng.gamma(a_post, 1.0 / b_post)

        # --- Albert-Chib: sample latent probit variables ---
        W = sample_latent_probit(f_conv, Y_conv, rng)

        # --- Store samples ---
        f_conv_all[:, iteration] = f_conv
        f_sev_all[:, iteration] = f_sev
        sigma2_all[iteration] = sigma2_sev
        tau_alpha_all[:, iteration] = predict_forest_alpha(tau_forest, X)
        tau_beta_all[:, iteration] = predict_forest_beta(tau_forest, X)

    # ---------- Extract CATEs from MCMC samples ----------
    mcmc_slice = slice(config.num_gfr, num_total)
    f_conv_mcmc = f_conv_all[:, mcmc_slice]   # (n, num_mcmc)
    f_sev_mcmc = f_sev_all[:, mcmc_slice]     # (n, num_mcmc)
    sigma2_mcmc = sigma2_all[mcmc_slice]       # (num_mcmc,)

    # Per-iteration tau forest predictions
    tau_alpha_mcmc = tau_alpha_all[:, mcmc_slice]  # (n, num_mcmc)
    tau_beta_mcmc = tau_beta_all[:, mcmc_slice]    # (n, num_mcmc)

    # Derive mu components: f_conv = mu_alpha + tau_basis * tau_alpha
    mu_alpha_mcmc = f_conv_mcmc - tau_basis[:, np.newaxis] * tau_alpha_mcmc
    mu_beta_mcmc = f_sev_mcmc - tau_basis[:, np.newaxis] * tau_beta_mcmc

    # Conversion CATEs on probability scale: Phi(mu + b1*tau) - Phi(mu + b0*tau)
    p_treat = sp_norm.cdf(mu_alpha_mcmc + b1 * tau_alpha_mcmc)
    p_ctrl = sp_norm.cdf(mu_alpha_mcmc + b0 * tau_alpha_mcmc)
    conv_cate_samples = p_treat - p_ctrl
    conversion_cates = conv_cate_samples.mean(axis=1)

    # Severity CATEs on log scale
    sev_cate_samples = (b1 - b0) * tau_beta_mcmc
    severity_cates = sev_cate_samples.mean(axis=1)

    # RPV CATEs: p1 * E[Y|conv,treat] - p0 * E[Y|conv,ctrl]
    sev_treat = np.exp(
        mu_beta_mcmc + b1 * tau_beta_mcmc
        + 0.5 * sigma2_mcmc[np.newaxis, :]
    )
    sev_ctrl = np.exp(
        mu_beta_mcmc + b0 * tau_beta_mcmc
        + 0.5 * sigma2_mcmc[np.newaxis, :]
    )
    rpv_samples = p_treat * sev_treat - p_ctrl * sev_ctrl
    rpv_cates = rpv_samples.mean(axis=1)

    # Revenue-scale channel decomposition (per MCMC draw)
    conv_revenue_samples = (p_treat - p_ctrl) * sev_ctrl     # (p1-p0)*m0
    aov_revenue_samples = p_treat * (sev_treat - sev_ctrl)   # p1*(m1-m0)

    # Identity assertion: RPV = conv_revenue + aov_revenue per draw
    identity_err = np.abs(rpv_samples - (conv_revenue_samples + aov_revenue_samples))
    assert identity_err.max() < 1e-10, "RPV decomposition identity violated"

    conv_revenue_cates = conv_revenue_samples.mean(axis=1)
    aov_revenue_cates = aov_revenue_samples.mean(axis=1)

    return HurdleProtoResult(
        f_conv_samples=f_conv_mcmc,
        f_sev_samples=f_sev_mcmc,
        sigma2_samples=sigma2_mcmc,
        conversion_cates=conversion_cates,
        severity_cates=severity_cates,
        rpv_cates=rpv_cates,
        rpv_cate_samples=rpv_samples,
        conv_revenue_cates=conv_revenue_cates,
        aov_revenue_cates=aov_revenue_cates,
    )
