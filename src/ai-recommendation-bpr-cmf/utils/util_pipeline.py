from typing import Callable, Literal

import numpy as np

from .util_commons import evaluate_ranking


def _build_grouped_interactions(
    primary_ids: np.ndarray,
    secondary_ids: np.ndarray,
    values: np.ndarray,
    n_primary: int,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Group secondary indices and confidence values by primary index."""
    order = np.argsort(primary_ids, kind="mergesort")
    sorted_p = primary_ids[order]
    sorted_s = secondary_ids[order]
    sorted_v = values[order]

    counts = np.bincount(sorted_p, minlength=n_primary)
    splits = np.cumsum(counts)[:-1]
    grouped_s = np.split(sorted_s, splits)
    grouped_v = np.split(sorted_v, splits)
    return grouped_s, grouped_v


def train_ALS(
    user_pos_items: list[np.ndarray],
    user_pos_conf: list[np.ndarray],
    item_pos_users: list[np.ndarray],
    item_pos_conf: list[np.ndarray],
    n_users: int,
    n_items: int,
    d: int = 32,
    reg: float = 10.0,
    n_iters: int = 15,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Train implicit-feedback ALS given per-user and per-item confidence lists."""
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 0.01, size=(n_users, d))
    Y = rng.normal(0.0, 0.01, size=(n_items, d))
    reg_eye = reg * np.eye(d, dtype=np.float64)

    for _ in range(n_iters):
        YtY = Y.T @ Y
        for u in range(n_users):
            items = user_pos_items[u]
            if items.size == 0:
                X[u] = 0.0
                continue
            c_u = user_pos_conf[u]
            Y_u = Y[items]
            A = YtY + (Y_u.T * (c_u - 1.0)) @ Y_u + reg_eye
            b = np.sum(Y_u * c_u[:, None], axis=0)
            X[u] = np.linalg.solve(A, b)

        XtX = X.T @ X
        for i in range(n_items):
            users = item_pos_users[i]
            if users.size == 0:
                Y[i] = 0.0
                continue
            c_i = item_pos_conf[i]
            X_i = X[users]
            A = XtX + (X_i.T * (c_i - 1.0)) @ X_i + reg_eye
            b = np.sum(X_i * c_i[:, None], axis=0)
            Y[i] = np.linalg.solve(A, b)

    return X, Y


def test_ALS(
    X: np.ndarray,
    Y: np.ndarray,
    train_seen_mask: np.ndarray,
    test_items_by_user: dict[int, set[int]],
    k: int = 10,
) -> tuple[float, float]:
    """Evaluate ALS latent factors with Recall@k and NDCG@k."""
    scores = X @ Y.T
    return evaluate_ranking(scores, train_seen_mask, test_items_by_user, k=k)


def train_cMF(
    train_users: np.ndarray,
    train_items: np.ndarray,
    train_ratings: np.ndarray,
    n_users: int,
    n_items: int,
    d: int = 32,
    reg: float = 10.0,
    alpha: float = 5.0,
    n_iters: int = 15,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Train confidence-weighted Matrix Factorization (cMF) via ALS."""
    conf = 1.0 + alpha * train_ratings.astype(np.float64)
    user_pos_items, user_pos_conf = _build_grouped_interactions(
        train_users, train_items, conf, n_users
    )
    item_pos_users, item_pos_conf = _build_grouped_interactions(
        train_items, train_users, conf, n_items
    )
    return train_ALS(
        user_pos_items=user_pos_items,
        user_pos_conf=user_pos_conf,
        item_pos_users=item_pos_users,
        item_pos_conf=item_pos_conf,
        n_users=n_users,
        n_items=n_items,
        d=d,
        reg=reg,
        n_iters=n_iters,
        seed=seed,
    )


def test_cMF(
    X: np.ndarray,
    Y: np.ndarray,
    train_seen_mask: np.ndarray,
    test_items_by_user: dict[int, set[int]],
    k: int = 10,
) -> tuple[float, float]:
    """Evaluate cMF latent factors with Recall@k and NDCG@k."""
    return test_ALS(X, Y, train_seen_mask, test_items_by_user, k=k)


def _sample_negative_items(
    users: np.ndarray,
    train_seen_mask: np.ndarray,
    n_items: int,
    rng: np.random.Generator,
    sampling: Literal["uniform", "popularity"] = "uniform",
    item_probs: np.ndarray | None = None,
) -> np.ndarray:
    """Sample one unseen negative item per user using rejection sampling."""
    n_samples = users.shape[0]
    if sampling == "popularity":
        if item_probs is None:
            raise ValueError("item_probs must be provided when sampling='popularity'")
        probs = np.asarray(item_probs, dtype=np.float64)
        probs = probs / probs.sum()
        neg_items = rng.choice(n_items, size=n_samples, replace=True, p=probs)
        invalid = train_seen_mask[users, neg_items]
        while np.any(invalid):
            n_invalid = int(np.sum(invalid))
            neg_items[invalid] = rng.choice(n_items, size=n_invalid, replace=True, p=probs)
            invalid = train_seen_mask[users, neg_items]
        return neg_items

    neg_items = rng.integers(0, n_items, size=n_samples)
    invalid = train_seen_mask[users, neg_items]
    while np.any(invalid):
        n_invalid = int(np.sum(invalid))
        neg_items[invalid] = rng.integers(0, n_items, size=n_invalid)
        invalid = train_seen_mask[users, neg_items]
    return neg_items


def train_BPR(
    train_users: np.ndarray,
    train_items: np.ndarray,
    n_users: int,
    n_items: int,
    train_seen_mask: np.ndarray,
    d: int = 32,
    lr: float = 0.05,
    reg: float = 0.01,
    n_epochs: int = 20,
    sampling: Literal["uniform", "popularity"] = "uniform",
    item_probs: np.ndarray | None = None,
    eval_callback: Callable[[int, np.ndarray, np.ndarray], tuple[float, float]] | None = None,
    seed: int = 42,
    batch_size: int = 512,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, float]]]:
    """Train BPR-MF via mini-batch SGD with uniform or popularity-weighted negative sampling."""
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 0.01, size=(n_users, d))
    Y = rng.normal(0.0, 0.01, size=(n_items, d))

    n_interactions = train_users.shape[0]
    history: list[dict[str, float]] = []

    for epoch in range(1, n_epochs + 1):
        perm = rng.permutation(n_interactions)
        u_perm = train_users[perm]
        i_perm = train_items[perm]
        j_perm = _sample_negative_items(
            users=u_perm,
            train_seen_mask=train_seen_mask,
            n_items=n_items,
            rng=rng,
            sampling=sampling,
            item_probs=item_probs,
        )

        for start in range(0, n_interactions, batch_size):
            end = min(start + batch_size, n_interactions)
            u = u_perm[start:end]
            i = i_perm[start:end]
            j = j_perm[start:end]

            x_u = X[u]
            y_i = Y[i]
            y_j = Y[j]

            x_uij = np.sum(x_u * (y_i - y_j), axis=1)
            # sigmoid(-x_uij) = 1 / (1 + exp(x_uij))
            g = 1.0 / (1.0 + np.exp(np.clip(x_uij, -30.0, 30.0)))

            grad_u = g[:, None] * (y_i - y_j) - reg * x_u
            grad_i = g[:, None] * x_u - reg * y_i
            grad_j = -g[:, None] * x_u - reg * y_j

            np.add.at(X, u, lr * grad_u)
            np.add.at(Y, i, lr * grad_i)
            np.add.at(Y, j, lr * grad_j)

        if eval_callback is not None:
            rec_k, ndcg_k = eval_callback(epoch, X, Y)
            history.append({"epoch": epoch, "recall": rec_k, "ndcg": ndcg_k})

    return X, Y, history


def test_BPR(
    X: np.ndarray,
    Y: np.ndarray,
    train_seen_mask: np.ndarray,
    test_items_by_user: dict[int, set[int]],
    k: int = 10,
) -> tuple[float, float]:
    """Evaluate BPR-MF latent factors with Recall@k and NDCG@k."""
    scores = X @ Y.T
    return evaluate_ranking(scores, train_seen_mask, test_items_by_user, k=k)
