from pathlib import Path
from typing import Any, Literal, Sequence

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


def run_p3_alpha_comparison(
    df_problem: pd.DataFrame,
    split: Literal["train", "test", "all"] = "all",
    data: dict[str, Any] | None = None,
    alphas: Sequence[float] = (0.0, 1.0, 5.0, 10.0, 20.0, 40.0),
    d: int = 32,
    reg: float = 10.0,
    n_iters: int = 15,
    k: int = 10,
    seed: int = 42,
    output_dir: Path | str | None = None,
    save_plot: bool = True,
) -> dict[str, Any]:
    """Compare cMF performance across multiple alpha values (0 to 40)."""
    if data is None:
        data = prepare_implicit_data(df_problem, split=split)

    n_users: int = data["n_users"]
    n_items: int = data["n_items"]
    train_users: np.ndarray = data["train_users"]
    train_items: np.ndarray = data["train_items"]
    train_ratings: np.ndarray = data["train_ratings"]
    train_seen_mask: np.ndarray = data["train_seen_mask"]
    test_items_by_user: dict[int, set[int]] = data["test_items_by_user"]

    has_test: bool = bool(data["has_test"])
    records: list[dict[str, float | None]] = []
    for alpha in alphas:
        X, Y = train_cMF(
            train_users=train_users,
            train_items=train_items,
            train_ratings=train_ratings,
            n_users=n_users,
            n_items=n_items,
            d=d,
            reg=reg,
            alpha=float(alpha),
            n_iters=n_iters,
            seed=seed,
        )
        if has_test:
            rec_k, ndcg_k = test_cMF(
                X=X,
                Y=Y,
                train_seen_mask=train_seen_mask,
                test_items_by_user=test_items_by_user,
                k=k,
            )
        else:
            rec_k, ndcg_k = None, None
        records.append({"alpha": float(alpha), "recall": rec_k, "ndcg": ndcg_k})

    results_df = pd.DataFrame(records)
    if has_test:
        best_row = results_df.loc[results_df["ndcg"].idxmax()]
        best_alpha: float | None = float(best_row["alpha"])
        best_recall: float | None = float(best_row["recall"])
        best_ndcg: float | None = float(best_row["ndcg"])
    else:
        best_alpha = None
        best_recall = None
        best_ndcg = None

    plot_path: Path | None = None
    if save_plot and has_test:
        out_dir = ensure_output_dir(output_dir)
        configure_matplotlib_korean()
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(results_df["alpha"], results_df["recall"], marker="o", label=f"Recall@{k}", color="#2b7bba")
        ax.plot(results_df["alpha"], results_df["ndcg"], marker="s", label=f"NDCG@{k}", color="#e36209")
        ax.set_xlabel("α (신뢰도 가중치)")
        ax.set_ylabel("Score")
        ax.set_title(f"문제 3: cMF α별 성능 비교 (d={d}, λ={reg}, iters={n_iters})")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()
        for _, row in results_df.iterrows():
            ax.annotate(f"{row['ndcg']:.4f}", (row["alpha"], row["ndcg"]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)

        fig.tight_layout()
        plot_path = out_dir / "p3_cmf_alpha_comparison.png"
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)

    return {
        "params": {"d": d, "reg": reg, "n_iters": n_iters, "seed": seed, "alphas": list(alphas)},
        "results": records,
        "results_df": results_df,
        "best_alpha": best_alpha,
        "best_recall": best_recall,
        "best_ndcg": best_ndcg,
        "plot_path": str(plot_path) if plot_path else None,
        "pipeline_refs": (train_ALS, test_ALS, recall, ndcg),
    }
