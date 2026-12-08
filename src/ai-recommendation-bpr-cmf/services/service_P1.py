from pathlib import Path
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..utils.util_commons import (
    configure_matplotlib_korean,
    ensure_output_dir,
    evaluate_ranking,
    ndcg,
    prepare_implicit_data,
    recall,
)


def run_p1_implicit_and_popularity(
    df_problem: pd.DataFrame,
    split: Literal["train", "test", "all"] = "all",
    alpha: float = 1.0,
    k: int = 10,
    output_dir: Path | str | None = None,
    save_plot: bool = True,
) -> dict[str, Any]:
    """Convert train ratings into implicit preference/confidence and evaluate popularity."""
    data = prepare_implicit_data(df_problem, split=split)
    n_users: int = data["n_users"]  # type: ignore[assignment]
    n_items: int = data["n_items"]  # type: ignore[assignment]
    train_users: np.ndarray = data["train_users"]  # type: ignore[assignment]
    train_items: np.ndarray = data["train_items"]  # type: ignore[assignment]
    train_ratings: np.ndarray = data["train_ratings"]  # type: ignore[assignment]
    train_seen_mask: np.ndarray = data["train_seen_mask"]  # type: ignore[assignment]
    item_pop_counts: np.ndarray = data["item_pop_counts"]  # type: ignore[assignment]
    test_items_by_user: dict[int, set[int]] = data["test_items_by_user"]  # type: ignore[assignment]
    unique_items: np.ndarray = data["unique_items"]  # type: ignore[assignment]

    # Preference matrix p (1 if rated in train, else 0) and confidence c = 1 + alpha * r
    p_matrix = train_seen_mask.astype(np.int8)
    c_matrix = np.ones((n_users, n_items), dtype=np.float32)
    c_matrix[train_users, train_items] = (1.0 + alpha * train_ratings).astype(np.float32)

    n_total_cells = n_users * n_items
    n_pos_cells = int(np.sum(p_matrix == 1))
    n_neg_cells = int(n_total_cells - n_pos_cells)

    # Popularity baseline: rank items by number of training ratings
    has_test: bool = bool(data["has_test"])
    pop_recall: float | None = None
    pop_ndcg: float | None = None
    if has_test:
        pop_scores = np.broadcast_to(item_pop_counts[None, :], (n_users, n_items))
        pop_recall, pop_ndcg = evaluate_ranking(
            pop_scores, train_seen_mask, test_items_by_user, k=k
        )

    plot_path: Path | None = None
    if save_plot:
        out_dir = ensure_output_dir(output_dir)
        configure_matplotlib_korean()
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

        # Left: p=1 vs p=0 cell counts
        axes[0].bar(["p = 1 (관측)", "p = 0 (미관측)"], [n_pos_cells, n_neg_cells], color=["#2b7bba", "#d0d7de"])
        axes[0].set_yscale("log")
        axes[0].set_title("학습 데이터 Implicit 선호(p) 분포 (log scale)")
        axes[0].set_ylabel("셀 수")
        for idx, val in enumerate([n_pos_cells, n_neg_cells]):
            axes[0].text(idx, val * 1.15, f"{val:,}", ha="center", va="bottom", fontsize=9)

        # Right: Top-10 most popular items by training rating count
        top10_idx = np.argsort(-item_pop_counts)[:10]
        top10_ids = [str(unique_items[i]) for i in top10_idx][::-1]
        top10_counts = item_pop_counts[top10_idx][::-1]
        axes[1].barh(top10_ids, top10_counts, color="#2b7bba")
        axes[1].set_title("학습 데이터 인기 Top-10 영화 (평점 수)")
        axes[1].set_xlabel("학습 평점 수")
        axes[1].set_ylabel("movie_id")

        fig.tight_layout()
        plot_path = out_dir / "p1_implicit_popularity.png"
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)

    return {
        "data": data,
        "alpha": alpha,
        "n_users": n_users,
        "n_items": n_items,
        "n_total_cells": n_total_cells,
        "n_pos_cells": n_pos_cells,
        "n_neg_cells": n_neg_cells,
        "p_matrix": p_matrix,
        "c_matrix": c_matrix,
        "c_mean": float(np.mean(c_matrix)),
        "c_pos_mean": float(np.mean(c_matrix[train_users, train_items])) if n_pos_cells > 0 else 1.0,
        "popularity_recall": pop_recall,
        "popularity_ndcg": pop_ndcg,
        "plot_path": str(plot_path) if plot_path else None,
        "metric_fns": (recall, ndcg),
    }
