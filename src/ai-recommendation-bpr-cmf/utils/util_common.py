from pathlib import Path
from typing import Iterable, Literal, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def recall(
    recommended: Sequence[int] | np.ndarray,
    ground_truth: set[int] | Iterable[int],
    k: int = 10,
) -> float:
    """Compute Recall@k for a single user's ranked recommendations."""
    gt_set = ground_truth if isinstance(ground_truth, set) else set(ground_truth)
    if not gt_set or k <= 0:
        return 0.0
    rec_k = list(recommended)[:k]
    hits = sum(1 for item in rec_k if item in gt_set)
    return hits / len(gt_set)


def ndcg(
    recommended: Sequence[int] | np.ndarray,
    ground_truth: set[int] | Iterable[int],
    k: int = 10,
) -> float:
    """Compute NDCG@k (binary relevance) for a single user's ranked recommendations."""
    gt_set = ground_truth if isinstance(ground_truth, set) else set(ground_truth)
    if not gt_set or k <= 0:
        return 0.0
    rec_k = list(recommended)[:k]
    dcg = 0.0
    for rank_idx, item in enumerate(rec_k):
        if item in gt_set:
            dcg += 1.0 / np.log2(rank_idx + 2.0)

    ideal_len = min(k, len(gt_set))
    idcg = sum(1.0 / np.log2(rank_idx + 2.0) for rank_idx in range(ideal_len))
    return float(dcg / idcg) if idcg > 0.0 else 0.0


def get_top_k_items(
    scores: np.ndarray,
    train_seen_mask: np.ndarray,
    k: int = 10,
) -> np.ndarray:
    """Return top-k item indices per user, excluding items seen in training."""
    masked_scores = np.where(train_seen_mask, -np.inf, scores)
    n_users, n_items = masked_scores.shape
    k_eff = min(k, n_items)
    if k_eff <= 0:
        return np.empty((n_users, 0), dtype=np.int64)

    # argpartition finds top-k unsorted, then sort only the top-k slice per user
    top_idx = np.argpartition(-masked_scores, k_eff - 1, axis=1)[:, :k_eff]
    row_idx = np.arange(n_users)[:, None]
    top_scores = masked_scores[row_idx, top_idx]
    order = np.argsort(-top_scores, axis=1, kind="stable")
    return top_idx[row_idx, order]


def evaluate_ranking(
    scores: np.ndarray,
    train_seen_mask: np.ndarray,
    test_items_by_user: dict[int, set[int]],
    k: int = 10,
) -> tuple[float, float]:
    """Compute mean Recall@k and NDCG@k across all users in test_items_by_user."""
    top_k = get_top_k_items(scores, train_seen_mask, k=k)
    recalls: list[float] = []
    ndcgs: list[float] = []
    for u_idx, gt_items in test_items_by_user.items():
        if not gt_items:
            continue
        rec_u = top_k[u_idx]
        recalls.append(recall(rec_u, gt_items, k=k))
        ndcgs.append(ndcg(rec_u, gt_items, k=k))

    if not recalls:
        return 0.0, 0.0
    return float(np.mean(recalls)), float(np.mean(ndcgs))


def ensure_output_dir(output_dir: Path | str | None = None) -> Path:
    """Resolve and create the outputs directory for visualizations."""
    if output_dir is not None:
        out = Path(output_dir)
    else:
        out = Path(__file__).resolve().parents[3] / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    return out


def configure_matplotlib_korean() -> None:
    """Configure matplotlib fonts so Korean labels render cleanly when available."""
    plt.rcParams["axes.unicode_minus"] = False
    for font_name in ["Malgun Gothic", "NanumGothic", "AppleGothic", "DejaVu Sans"]:
        try:
            plt.rcParams["font.family"] = font_name
            break
        except Exception:
            continue


def prepare_implicit_data(
    df_problem: pd.DataFrame,
    split: Literal["train", "test", "all"] = "all",
) -> dict[str, object]:
    """Validate eval DataFrame, index users/items, and build implicit train/test structures.

    split behavior:
    - "all": train on split=="train", evaluate on split=="test" (default assignment mode).
    - "train": filter to split=="train" only and skip test evaluation (test_items_by_user is empty).
    - "test": raises ValueError because training interactions are required.
    """
    if split not in ("train", "test", "all"):
        raise ValueError(f"지원하지 않는 split 값입니다: {split}")
    if split == "test":
        raise ValueError(
            "split='test' 모드에서는 학습용 train 데이터가 없어 모델을 학습할 수 없습니다. "
            "전체 학습/평가는 split='all'을 사용하세요."
        )

    required_cols = {"user_id", "movie_id", "rating", "split"}
    missing = required_cols - set(df_problem.columns)
    if missing:
        raise ValueError(f"필수 컬럼이 누락되었습니다: {sorted(missing)}")
    if df_problem.empty:
        raise ValueError("입력 데이터프레임이 비어 있습니다.")

    for col in ("user_id", "movie_id", "rating", "split"):
        if df_problem[col].isna().any():
            raise ValueError(f"컬럼 '{col}'에 결측치(NaN)가 포함되어 있습니다.")

    invalid_splits = set(df_problem["split"].unique()) - {"train", "test"}
    if invalid_splits:
        raise ValueError(f"허용되지 않는 split 값이 포함되어 있습니다: {sorted(invalid_splits)}")

    ratings_all = df_problem["rating"].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(ratings_all)) or np.any(ratings_all <= 0):
        raise ValueError("rating 컬럼은 0보다 큰 유한한 수치여야 합니다.")

    train_df = df_problem[df_problem["split"] == "train"]
    if train_df.empty:
        raise ValueError("학습용 split=='train' 데이터가 비어 있습니다.")

    test_df = df_problem[df_problem["split"] == "test"] if split == "all" else df_problem.iloc[0:0]
    if split == "all" and test_df.empty:
        raise ValueError("평가용 split=='test' 데이터가 비어 있습니다.")

    active_df = train_df if split == "train" else df_problem
    unique_users = np.sort(active_df["user_id"].unique())
    unique_items = np.sort(active_df["movie_id"].unique())
    user_to_idx = {int(u): idx for idx, u in enumerate(unique_users)}
    item_to_idx = {int(i): idx for idx, i in enumerate(unique_items)}

    n_users = len(unique_users)
    n_items = len(unique_items)

    train_users = train_df["user_id"].map(user_to_idx).to_numpy(dtype=np.int64)
    train_items = train_df["movie_id"].map(item_to_idx).to_numpy(dtype=np.int64)
    train_ratings = train_df["rating"].to_numpy(dtype=np.float64)

    train_seen_mask = np.zeros((n_users, n_items), dtype=bool)
    train_seen_mask[train_users, train_items] = True

    item_pop_counts = np.bincount(train_items, minlength=n_items).astype(np.float64)

    test_items_by_user: dict[int, set[int]] = {}
    if not test_df.empty:
        test_u = test_df["user_id"].map(user_to_idx).to_numpy(dtype=np.int64)
        test_i = test_df["movie_id"].map(item_to_idx).to_numpy(dtype=np.int64)
        for u_idx, i_idx in zip(test_u, test_i):
            test_items_by_user.setdefault(int(u_idx), set()).add(int(i_idx))

    return {
        "split": split,
        "has_test": bool(test_items_by_user),
        "n_users": n_users,
        "n_items": n_items,
        "unique_users": unique_users,
        "unique_items": unique_items,
        "user_to_idx": user_to_idx,
        "item_to_idx": item_to_idx,
        "train_users": train_users,
        "train_items": train_items,
        "train_ratings": train_ratings,
        "train_seen_mask": train_seen_mask,
        "item_pop_counts": item_pop_counts,
        "test_items_by_user": test_items_by_user,
    }
