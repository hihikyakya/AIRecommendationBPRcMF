from pathlib import Path
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..utils.util_commons import (
    configure_matplotlib_korean,
    ensure_output_dir,
    ndcg,
    prepare_implicit_data,
    recall,
)
from ..utils.util_pipeline import train_ALS, test_ALS, train_cMF, test_cMF


def run_p2_cmf(
    df_problem: pd.DataFrame,
    split: Literal["train", "test", "all"] = "all",
    data: dict[str, Any] | None = None,
    popularity_metrics: tuple[float | None, float | None] | None = None,
    d: int = 32,
    reg: float = 10.0,
    alpha: float = 5.0,
    n_iters: int = 15,
    k: int = 10,
    seed: int = 42,
    output_dir: Path | str | None = None,
    save_plot: bool = True,
) -> dict[str, Any]:
    """Train cMF via ALS and compare Recall@10 and NDCG@10 against popularity."""
    if data is None:
        data = prepare_implicit_data(df_problem, split=split)

    n_users: int = data["n_users"]
    n_items: int = data["n_items"]
    train_users: np.ndarray = data["train_users"]
    train_items: np.ndarray = data["train_items"]
    train_ratings: np.ndarray = data["train_ratings"]
    train_seen_mask: np.ndarray = data["train_seen_mask"]
    test_items_by_user: dict[int, set[int]] = data["test_items_by_user"]

    X, Y = train_cMF(
        train_users=train_users,
        train_items=train_items,
        train_ratings=train_ratings,
        n_users=n_users,
        n_items=n_items,
        d=d,
        reg=reg,
        alpha=alpha,
        n_iters=n_iters,
        seed=seed,
    )
    has_test: bool = bool(data["has_test"])
    cmf_recall: float | None = None
    cmf_ndcg: float | None = None
    if has_test:
        cmf_recall, cmf_ndcg = test_cMF(
            X=X,
            Y=Y,
            train_seen_mask=train_seen_mask,
            test_items_by_user=test_items_by_user,
            k=k,
        )

    plot_path: Path | None = None
    if (
        save_plot
        and has_test
        and cmf_recall is not None
        and cmf_ndcg is not None
        and popularity_metrics is not None
        and popularity_metrics[0] is not None
        and popularity_metrics[1] is not None
    ):
        pop_recall, pop_ndcg = popularity_metrics
        out_dir = ensure_output_dir(output_dir)
        configure_matplotlib_korean()

        fig, ax = plt.subplots(figsize=(7, 4.5))
        x_pos = np.arange(2)
        width = 0.35
        ax.bar(x_pos - width / 2, [pop_recall, pop_ndcg], width, label="인기 추천 (Popularity)", color="#8b949e")
        ax.bar(x_pos + width / 2, [cmf_recall, cmf_ndcg], width, label=f"cMF (d={d}, λ={reg}, α={alpha})", color="#2b7bba")
        ax.set_xticks(x_pos)
        ax.set_xticklabels([f"Recall@{k}", f"NDCG@{k}"])
        ax.set_ylabel("Score")
        ax.set_title("문제 2: 인기 추천 vs cMF 성능 비교")
        ax.legend()
        for idx, val in enumerate([pop_recall, pop_ndcg]):
            ax.text(idx - width / 2, val + 0.002, f"{val:.4f}", ha="center", va="bottom", fontsize=9)
        for idx, val in enumerate([cmf_recall, cmf_ndcg]):
            ax.text(idx + width / 2, val + 0.002, f"{val:.4f}", ha="center", va="bottom", fontsize=9)

        fig.tight_layout()
        plot_path = out_dir / "p2_cmf_vs_popularity.png"
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)

    return {
        "params": {"d": d, "reg": reg, "alpha": alpha, "n_iters": n_iters, "seed": seed},
        "cmf_recall": cmf_recall,
        "cmf_ndcg": cmf_ndcg,
        "popularity_recall": popularity_metrics[0] if popularity_metrics else None,
        "popularity_ndcg": popularity_metrics[1] if popularity_metrics else None,
        "X": X,
        "Y": Y,
        "plot_path": str(plot_path) if plot_path else None,
        "pipeline_refs": (train_ALS, test_ALS, recall, ndcg),
    }
