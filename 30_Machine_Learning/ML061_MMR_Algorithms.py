# Describtion
# MMR sampling with interchangeable directional and distance-based similarities.

################################################################################################
# File Initiate
################################################################################################
from functools import partial
from typing import Callable

import numpy as np
import matplotlib.pyplot as plt

################################################################################################
# Common Used Functions
################################################################################################
# -----------------------------------------------------------------------------------------------
# 예제 데이터 생성
def make_2d_example_data(size=50, dim=2, seed=None):
    """
    3개의 서로 다른 클러스터로 구성된 2차원 후보 데이터를 생성한다.

    반환
    ----
    X : shape (N, 2)
        후보 점들
    labels : shape (N,)
        각 점이 속한 원래 클러스터 라벨
    """
    rng = np.random.default_rng(seed)

    # 세 개의 의미적으로 다른 군집이라고 가정
    cluster_a = rng.normal(loc=[2.7, 1.5], scale=[0.05, 0.05], size=(size, dim))
    cluster_b = rng.normal(loc=[-1.8, 2.6], scale=[0.2, 0.2], size=(size, dim))
    cluster_c = rng.normal(loc=[0.2, -2.2], scale=[0.3, 0.3], size=(size, dim))

    X = np.vstack([cluster_a, cluster_b, cluster_c])
    labels = np.array(
        ["Cluster A"] * len(cluster_a)
        + ["Cluster B"] * len(cluster_b)
        + ["Cluster C"] * len(cluster_c)
    )

    return X, labels
# -----------------------------------------------------------------------------------------------

# -----------------------------------------------------------------------------------------------
def _l2_normalize(arr: np.ndarray, axis: int = 1, eps: float = 1e-12) -> np.ndarray:
    """
    Row-wise L2 normalization using NumPy only.
    """
    arr = np.asarray(arr, dtype=float)
    norms = np.linalg.norm(arr, axis=axis, keepdims=True)
    norms = np.maximum(norms, eps)
    return arr / norms

def _prepare_similarity_inputs(
    a: np.ndarray, b: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Convert vector inputs to finite, dimension-compatible row matrices.

    Args:
        a: Vectors with shape (N, d) or (d,).
        b: Vectors with shape (M, d) or (d,); None uses a.
    Returns:
        Two matrices with matching feature dimensions.
    Raises:
        ValueError: Inputs are not finite row matrices with matching dimensions.
    """
    a = np.asarray(a, dtype=float)
    if a.ndim == 1:
        a = a.reshape(1, -1)
    b = a if b is None else np.asarray(b, dtype=float)
    if b.ndim == 1:
        b = b.reshape(1, -1)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError("Similarity inputs must have shapes (N, d) and (M, d)")
    if a.shape[1] == 0 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Similarity inputs must have finite values and at least one feature")
    return a, b


# ----------------------------------------------------------------------------------------------
def _cosine_similarity(
    a: np.ndarray, b: np.ndarray | None = None, eps: float = 1e-12
) -> np.ndarray:
    """
    Cosine similarity using NumPy only.

    Parameters
    ----------
    a : np.ndarray, shape (N, d) or (d,)
    b : np.ndarray, shape (M, d) or (d,), optional

    Returns
    -------
    sim : np.ndarray, shape (N, M)
    """
    a, b = _prepare_similarity_inputs(a=a, b=b)
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")

    a_norm = np.linalg.norm(a, axis=1, keepdims=True)
    b_norm = np.linalg.norm(b, axis=1, keepdims=True)

    a_norm = np.maximum(a_norm, eps)
    b_norm = np.maximum(b_norm, eps)

    sim = (a @ b.T) / (a_norm @ b_norm.T)
    return sim


# ----------------------------------------------------------------------------------------------
def _euclidean_distances(a: np.ndarray, b: np.ndarray | None = None) -> np.ndarray:
    """Compute pairwise Euclidean distances without an (N, M, d) allocation.

    Args:
        a: Vectors with shape (N, d) or (d,).
        b: Vectors with shape (M, d) or (d,); None uses a.
    Returns:
        Distance matrix with shape (N, M).
    Raises:
        ValueError: Inputs have incompatible dimensions or nonfinite values.
    """
    a, b = _prepare_similarity_inputs(a=a, b=b)
    distances = np.zeros((a.shape[0], b.shape[0]), dtype=float)
    for feature_index in range(a.shape[1]):
        # Accumulating via hypot preserves small distances in translated clusters.
        np.hypot(
            distances, a[:, feature_index, None] - b[None, :, feature_index], out=distances
        )
    return distances


# ----------------------------------------------------------------------------------------------
def _rbf_similarity(
    a: np.ndarray, b: np.ndarray | None = None, sigma: float = 1.0
) -> np.ndarray:
    """Gaussian RBF similarity: exp(-0.5 * (Euclidean distance / sigma)**2).

    Args:
        a: Vectors with shape (N, d) or (d,).
        b: Vectors with shape (M, d) or (d,); None uses a.
        sigma: Positive bandwidth in coordinate units, shared across MMR calls.
    Returns:
        Similarities in [0, 1], with shape (N, M).
    Raises:
        ValueError: sigma is not finite/positive or vector inputs are invalid.
    """
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be finite and positive")
    return np.exp(-0.5 * (_euclidean_distances(a=a, b=b) / sigma) ** 2)


# ----------------------------------------------------------------------------------------------
def _laplacian_similarity(
    a: np.ndarray, b: np.ndarray | None = None, scale: float = 1.0
) -> np.ndarray:
    """Laplacian similarity: exp(-Manhattan distance / scale).

    Args:
        a: Vectors with shape (N, d) or (d,).
        b: Vectors with shape (M, d) or (d,); None uses a.
        scale: Positive distance scale in coordinate units, shared across calls.
    Returns:
        Similarities in [0, 1], with shape (N, M).
    Raises:
        ValueError: scale is not finite/positive or vector inputs are invalid.
    """
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be finite and positive")
    a, b = _prepare_similarity_inputs(a=a, b=b)
    distances = np.zeros((a.shape[0], b.shape[0]), dtype=float)
    for feature_index in range(a.shape[1]):
        distances += np.abs(a[:, feature_index, None] - b[None, :, feature_index])
    return np.exp(-distances / scale)


# ----------------------------------------------------------------------------------------------
def _inverse_euclidean_similarity(
    a: np.ndarray, b: np.ndarray | None = None, scale: float = 1.0
) -> np.ndarray:
    """Inverse-distance similarity: 1 / (1 + Euclidean distance / scale).

    Args:
        a: Vectors with shape (N, d) or (d,).
        b: Vectors with shape (M, d) or (d,); None uses a.
        scale: Positive distance scale in coordinate units, shared across calls.
    Returns:
        Similarities in (0, 1], with shape (N, M).
    Raises:
        ValueError: scale is not finite/positive or vector inputs are invalid.
    """
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be finite and positive")
    return 1.0 / (1.0 + _euclidean_distances(a=a, b=b) / scale)


# ----------------------------------------------------------------------------------------------
def _negative_euclidean_similarity(
    a: np.ndarray, b: np.ndarray | None = None, scale: float = 1.0
) -> np.ndarray:
    """Negative distance: -Euclidean distance / scale (higher means closer).

    Args:
        a: Vectors with shape (N, d) or (d,).
        b: Vectors with shape (M, d) or (d,); None uses a.
        scale: Positive shared distance scale; scores are unbounded below.
    Returns:
        Nonpositive similarities with shape (N, M). With lambda=0, MMR selects
        the farthest point from its nearest selected/existing point each step.
    Raises:
        ValueError: scale is not finite/positive or vector inputs are invalid.
    """
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be finite and positive")
    return -_euclidean_distances(a=a, b=b) / scale


# ----------------------------------------------------------------------------------------------
def _evaluate_similarity(
    similarity_function: Callable[..., np.ndarray], a: np.ndarray, b: np.ndarray
) -> np.ndarray:
    """Evaluate a callback and check the matrix contract required by MMR.

    Args:
        similarity_function: Callable accepting a and b keyword arguments.
        a: Left row matrix.
        b: Right row matrix.
    Returns:
        Finite similarity matrix with shape (len(a), len(b)).
    Raises:
        ValueError: The callback returns the wrong shape or nonfinite scores.
    """
    similarities = np.asarray(similarity_function(a=a, b=b), dtype=float)
    if similarities.shape != (a.shape[0], b.shape[0]):
        raise ValueError(
            "similarity_function must return shape "
            f"{(a.shape[0], b.shape[0])}; got {similarities.shape}"
        )
    if not np.isfinite(similarities).all():
        raise ValueError("similarity_function must return finite scores")
    return similarities

# ------------------------------------------------------------------------------------------------

def mmr_sample(
    X: np.ndarray,
    k: int,
    query: np.ndarray | None = None,
    lambda_param: float | None = None,
    existing_indices: list[int] | None = None,
    existing_vectors: np.ndarray | None = None,
    exclude_existing_from_candidates: bool = True,
    normalize_vectors: bool | None = None,
    return_scores: bool = False,
    random_state: int | None = None,
    similarity_function: Callable[..., np.ndarray] = _cosine_similarity,
) -> list[int] | tuple[list[int], list[float]]:
    """
    MMR-based sampling with support for pre-selected existing samples.

    Parameters
    ----------
    X : np.ndarray, shape (N, d)
        Candidate vectors.
    k : int
        Number of NEW samples to select.
    query : np.ndarray, shape (d,) or (1, d), optional
        Query vector. If None, centroid of X is used.
    lambda_param : float or None, default=None
        Trade-off between relevance and diversity.
        Higher => more relevance, lower => more diversity.
        None draws a random weight for each step, as in the original sampler.
    existing_indices : list[int], optional
        Indices of already-selected samples inside X.
    existing_vectors : np.ndarray, shape (M, d), optional
        Already-selected sample vectors not necessarily inside X.
    exclude_existing_from_candidates : bool, default=True
        If True, existing_indices are excluded from new selection candidates.
    normalize_vectors : bool or None, default=None
        None enables L2 normalization only for the default cosine function.
        False preserves original coordinate distances; True explicitly applies
        row-wise L2 normalization before any similarity function.
    return_scores : bool, default=False
        If True, also return selected scores.
    random_state : int or None, default=None
        Random seed used when lambda_param is None.
    similarity_function : callable, default=_cosine_similarity
        Accepts a and b keyword arguments, each a 2D matrix, and returns an
        (N, M) matrix where higher scores mean more similar vectors. The same
        function is used for query, candidate, and external-existing scores.
        Use functools.partial to fix sigma/scale for distance kernels. Keep
        those parameters and score scales consistent across all calls; do not
        estimate or rescale them separately for each input pair.

    Returns
    -------
    selected_indices : list[int]
        Indices of newly selected samples from X.
    selected_scores : list[float], optional
        Returned only if return_scores=True.

    Raises
    ------
    ValueError
        Inputs or similarity output shapes/values are invalid.
    TypeError
        similarity_function is not callable or does not accept a and b.
    """
    if not callable(similarity_function):
        raise TypeError("similarity_function must be callable")
    if not isinstance(k, (int, np.integer)) or k < 0:
        raise ValueError("k must be a nonnegative integer")
    if lambda_param is not None and (
        not np.isfinite(lambda_param) or not 0 <= lambda_param <= 1
    ):
        raise ValueError("lambda_param must be None or a finite value in [0, 1]")
    rng = np.random.RandomState(seed=random_state)
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] == 0 or not np.isfinite(X).all():
        raise ValueError("X must have shape (N, d), at least one feature, and finite values")
    N, d = X.shape
    if k == 0 or N == 0:
        return ([], []) if return_scores else []

    existing_indices = [] if existing_indices is None else list(existing_indices)

    if existing_vectors is not None:
        existing_vectors = np.asarray(existing_vectors, dtype=float)
        if existing_vectors.ndim == 1:
            existing_vectors = existing_vectors.reshape(1, -1)
        if existing_vectors.ndim != 2 or existing_vectors.shape[1] != d:
            raise ValueError("existing_vectors must have shape (M, d) with same d as X")
        if not np.isfinite(existing_vectors).all():
            raise ValueError("existing_vectors must contain finite values")

    if query is None:
        query_vec = X.mean(axis=0, keepdims=True)
    else:
        query_vec = np.asarray(query, dtype=float)
        if query_vec.ndim == 1:
            query_vec = query_vec.reshape(1, -1)
        if query_vec.shape != (1, d) or not np.isfinite(query_vec).all():
            raise ValueError("query must be one finite vector with dimension d matching X")

    # Preserve cosine defaults while keeping distance-based inputs in coordinate space.
    if normalize_vectors is None:
        normalize_vectors = similarity_function is _cosine_similarity
    if normalize_vectors:
        X_proc = _l2_normalize(arr=X, axis=1)
        query_proc = _l2_normalize(arr=query_vec, axis=1)
        if existing_vectors is not None:
            existing_proc = _l2_normalize(arr=existing_vectors, axis=1)
        else:
            existing_proc = None

    else:
        X_proc = X
        query_proc = query_vec
        existing_proc = existing_vectors

    query_sim = _evaluate_similarity(
        similarity_function=similarity_function, a=X_proc, b=query_proc
    ).reshape(-1)
    pairwise_sim_x = _evaluate_similarity(
        similarity_function=similarity_function, a=X_proc, b=X_proc
    )

    # candidate mask
    candidate_mask = np.ones(N, dtype=bool)
    if exclude_existing_from_candidates and len(existing_indices) > 0:
        candidate_mask[existing_indices] = False

    # initialize max similarity to selected/existing set
    max_sim_to_selected = np.full(N, -np.inf)

    has_any_seed = False

    # existing samples inside X
    if len(existing_indices) > 0:
        seed_sim_from_indices = pairwise_sim_x[:, existing_indices]
        if seed_sim_from_indices.ndim == 1:
            seed_sim_from_indices = seed_sim_from_indices.reshape(-1, 1)
        max_sim_to_selected = np.maximum(
            max_sim_to_selected,
            seed_sim_from_indices.max(axis=1)
        )
        has_any_seed = True

    # existing external vectors
    if existing_proc is not None and len(existing_proc) > 0:
        sim_to_external = _evaluate_similarity(
            similarity_function=similarity_function, a=X_proc, b=existing_proc
        )

        if sim_to_external.ndim == 1:
            sim_to_external = sim_to_external.reshape(-1, 1)

        max_sim_to_selected = np.maximum(
            max_sim_to_selected,
            sim_to_external.max(axis=1)
        )
        has_any_seed = True

    selected = []
    selected_scores = []

    # If no existing seed at all, choose first by highest relevance
    if not has_any_seed:
        masked_query_sim = np.where(candidate_mask, query_sim, -np.inf)
        first_idx = int(np.argmax(masked_query_sim))
        if np.isneginf(masked_query_sim[first_idx]):
            return ([], []) if return_scores else []
        selected.append(first_idx)
        selected_scores.append(float(query_sim[first_idx]))
        candidate_mask[first_idx] = False
        max_sim_to_selected = pairwise_sim_x[:, first_idx].copy()

    # Continue selecting until k new samples are chosen
    while len(selected) < k:
        if has_any_seed:
            # when seeded by existing set, use MMR directly from the beginning
            penalty = np.where(np.isfinite(max_sim_to_selected), max_sim_to_selected, 0.0)
        else:
            penalty = max_sim_to_selected
        
        if lambda_param is None:
            lambda_param_apply = rng.rand()
        else:
            lambda_param_apply = lambda_param
        scores = lambda_param_apply * query_sim - (1 - lambda_param_apply) * penalty
        scores[~candidate_mask] = -np.inf

        next_idx = int(np.argmax(scores))
        if np.isneginf(scores[next_idx]):
            break

        selected.append(next_idx)
        selected_scores.append(float(scores[next_idx]))
        candidate_mask[next_idx] = False

        max_sim_to_selected = np.maximum(max_sim_to_selected, pairwise_sim_x[:, next_idx])

    if return_scores:
        return selected, selected_scores
    return selected


################################################################################################
# Sampling example
################################################################################################
X, labels = make_2d_example_data(size=1000, seed=42)
X_A = X[labels == 'Cluster A']

plt.scatter(X_A[:, 0], X_A[:, 1], color='steelblue', alpha=0.2)
plt.show()

n = 20
rng = np.random.RandomState(seed=42)
# Random-Sample: use unique indices for a reproducible comparison.
random_idx = rng.choice(a=np.arange(len(X_A)), size=n, replace=False)
print(random_idx)

plt.scatter(X_A[:, 0], X_A[:, 1], color='steelblue', alpha=0.2)
plt.scatter(X_A[random_idx][:, 0], X_A[random_idx][:, 1], edgecolor='red', color='none')
plt.show()

# MMR-Sample: sigma is fixed relative to Cluster A's coordinate spread (0.05).
# Alternatives: _cosine_similarity, partial(_laplacian_similarity, scale=0.1),
# partial(_inverse_euclidean_similarity, scale=0.05), _negative_euclidean_similarity.

# mmr_idx = mmr_sample(
#     X=X_A, k=n, lambda_param=0.0,
#     similarity_function=partial(_rbf_similarity, sigma=0.1),
#     normalize_vectors=False,
# )
mmr_idx = mmr_sample(
    X=X_A, k=n, lambda_param=0.3,
    similarity_function=partial(_negative_euclidean_similarity),
    normalize_vectors=False,
)
print(mmr_idx)

plt.scatter(X_A[:, 0], X_A[:, 1], color='steelblue', alpha=0.2)
plt.scatter(X_A[mmr_idx][:, 0], X_A[mmr_idx][:, 1], edgecolor='blue', color='none')
plt.show()
