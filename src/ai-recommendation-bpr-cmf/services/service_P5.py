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
from ..utils.util_pipeline import train_BPR, test_BPR


def run_p5_popularity_bpr_and_compare(
    df_problem: pd.DataFrame,
    split: Literal["train", "test", "all"] = "all",
    data: dict[str, Any] | None = None,
    popularity_metrics: tuple[float | None, float | None] | None = None,
    best_cmf_info: dict[str, Any] | None = None,
    bpr_uniform_metrics: tuple[float | None, float | None] | None = None,
    d: int = 32,
    lr: float = 0.05,
    reg: float = 0.01,
    n_epochs: int = 20,
    k: int = 10,
    seed: int = 42,
    batch_size: int = 512,
    output_dir: Path | str | None = None,
    save_plot: bool = True,
) -> dict[str, Any]:
    """Train BPR with popularity-proportional negative sampling and compare all 4 models."""
    if data is None:
        data = prepare_implicit_data(df_problem, split=split)

    n_users: int = data["n_users"]
    n_items: int = data["n_items"]
    train_users: np.ndarray = data["train_users"]
    train_items: np.ndarray = data["train_items"]
    train_seen_mask: np.ndarray = data["train_seen_mask"]
    item_pop_counts: np.ndarray = data["item_pop_counts"]
    test_items_by_user: dict[int, set[int]] = data["test_items_by_user"]

    has_test: bool = bool(data["has_test"])

    def _eval_cb(epoch: int, X_cur: np.ndarray, Y_cur: np.ndarray) -> tuple[float, float]:
        return test_BPR(
            X=X_cur,
            Y=Y_cur,
            train_seen_mask=train_seen_mask,
            test_items_by_user=test_items_by_user,
            k=k,
        )

    X, Y, history = train_BPR(
        train_users=train_users,
        train_items=train_items,
        n_users=n_users,
        n_items=n_items,
        train_seen_mask=train_seen_mask,
        d=d,
        lr=lr,
        reg=reg,
        n_epochs=n_epochs,
        sampling="popularity",
        item_probs=item_pop_counts,
        eval_callback=_eval_cb if has_test else None,
        seed=seed,
        batch_size=batch_size,
    )

    pop_bpr_recall: float | None = float(history[-1]["recall"]) if history else None
    pop_bpr_ndcg: float | None = float(history[-1]["ndcg"]) if history else None

    rows: list[dict[str, Any]] = []
    if has_test:
        if popularity_metrics is not None and popularity_metrics[0] is not None:
            rows.append(
                {
                    "Model": "인기 추천 (Popularity)",
                    f"Recall@{k}": popularity_metrics[0],
                    f"NDCG@{k}": popularity_metrics[1],
                }
            )
        if best_cmf_info is not None and best_cmf_info.get("best_ndcg") is not None:
            rows.append(
                {
                    "Model": f"cMF (α={best_cmf_info['best_alpha']})",
                    f"Recall@{k}": best_cmf_info["best_recall"],
                    f"NDCG@{k}": best_cmf_info["best_ndcg"],
                }
            )
        if bpr_uniform_metrics is not None and bpr_uniform_metrics[0] is not None:
            rows.append(
                {
                    "Model": "BPR (균등 추출)",
                    f"Recall@{k}": bpr_uniform_metrics[0],
                    f"NDCG@{k}": bpr_uniform_metrics[1],
                }
            )
        rows.append(
            {
                "Model": "BPR (인기 비례 추출)",
                f"Recall@{k}": pop_bpr_recall,
                f"NDCG@{k}": pop_bpr_ndcg,
            }
        )

    comparison_df = pd.DataFrame(rows)

    plot_path: Path | None = None
    if save_plot and has_test and len(comparison_df) > 0:
        out_dir = ensure_output_dir(output_dir)
        configure_matplotlib_korean()

        fig, ax = plt.subplots(figsize=(9, 4.8))
        x_pos = np.arange(len(comparison_df))
        width = 0.36
        rec_vals = comparison_df[f"Recall@{k}"].to_numpy()
        ndcg_vals = comparison_df[f"NDCG@{k}"].to_numpy()

        ax.bar(x_pos - width / 2, rec_vals, width, label=f"Recall@{k}", color="#2b7bba")
        ax.bar(x_pos + width / 2, ndcg_vals, width, label=f"NDCG@{k}", color="#e36209")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(comparison_df["Model"], rotation=10)
        ax.set_ylabel("Score")
        ax.set_title("문제 5: 추천 모델 최종 성능 비교")
        ax.legend()
        for idx, val in enumerate(rec_vals):
            ax.text(idx - width / 2, val + 0.002, f"{val:.4f}", ha="center", va="bottom", fontsize=8)
        for idx, val in enumerate(ndcg_vals):
            ax.text(idx + width / 2, val + 0.002, f"{val:.4f}", ha="center", va="bottom", fontsize=8)

        fig.tight_layout()
        plot_path = out_dir / "p5_model_comparison.png"
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)

    return {
        "params": {
            "d": d,
            "lr": lr,
            "reg": reg,
            "n_epochs": n_epochs,
            "seed": seed,
            "batch_size": batch_size,
            "sampling": "popularity",
        },
        "history": history,
        "final_recall": pop_bpr_recall,
        "final_ndcg": pop_bpr_ndcg,
        "comparison_df": comparison_df,
        "X": X,
        "Y": Y,
        "plot_path": str(plot_path) if plot_path else None,
        "metric_refs": (recall, ndcg),
    }
