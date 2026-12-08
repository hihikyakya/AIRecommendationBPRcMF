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


def run_p4_bpr_uniform(
    df_problem: pd.DataFrame,
    split: Literal["train", "test", "all"] = "all",
    data: dict[str, Any] | None = None,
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
    """Train BPR-MF via SGD with uniform negative sampling and plot metrics by epoch."""
    if data is None:
        data = prepare_implicit_data(df_problem, split=split)

    n_users: int = data["n_users"]
    n_items: int = data["n_items"]
    train_users: np.ndarray = data["train_users"]
    train_items: np.ndarray = data["train_items"]
    train_seen_mask: np.ndarray = data["train_seen_mask"]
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
        sampling="uniform",
        item_probs=None,
        eval_callback=_eval_cb if has_test else None,
        seed=seed,
        batch_size=batch_size,
    )

    final_recall: float | None = float(history[-1]["recall"]) if history else None
    final_ndcg: float | None = float(history[-1]["ndcg"]) if history else None

    plot_path: Path | None = None
    if save_plot and history:
        out_dir = ensure_output_dir(output_dir)
        configure_matplotlib_korean()
        epochs = [h["epoch"] for h in history]
        recalls = [h["recall"] for h in history]
        ndcgs = [h["ndcg"] for h in history]

        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(epochs, recalls, marker="o", label=f"Recall@{k}", color="#2b7bba")
        ax.plot(epochs, ndcgs, marker="s", label=f"NDCG@{k}", color="#2ea043")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Score")
        ax.set_title(f"문제 4: BPR (균등 음성 샘플링) Epoch별 성능 (d={d}, η={lr}, λ={reg})")
        ax.set_xticks(epochs)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()

        fig.tight_layout()
        plot_path = out_dir / "p4_bpr_uniform_epochs.png"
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
            "sampling": "uniform",
        },
        "history": history,
        "final_recall": final_recall,
        "final_ndcg": final_ndcg,
        "X": X,
        "Y": Y,
        "plot_path": str(plot_path) if plot_path else None,
        "metric_refs": (recall, ndcg),
    }
