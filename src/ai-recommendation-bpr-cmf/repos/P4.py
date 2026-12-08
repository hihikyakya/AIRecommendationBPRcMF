from pathlib import Path
from typing import Any, Literal

import pandas as pd

from ..services.service_P4 import run_p4_bpr_uniform


def solve(
    df_problem: pd.DataFrame,
    split: Literal["train", "test", "all"] = "all",
    p1_res: dict[str, Any] | None = None,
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
    """문제 4: BPR(균등 음성 샘플링)을 SGD로 학습하고 epoch별 Recall@10, NDCG@10 시각화."""
    data = p1_res["data"] if p1_res else None
    res = run_p4_bpr_uniform(
        df_problem=df_problem,
        split=split,
        data=data,
        d=d,
        lr=lr,
        reg=reg,
        n_epochs=n_epochs,
        k=k,
        seed=seed,
        batch_size=batch_size,
        output_dir=output_dir,
        save_plot=save_plot,
    )
    print(f"\n[문제 4] BPR 학습 - 균등 음성 샘플링 (split={split}, d={d}, η={lr}, λ={reg}, epochs={n_epochs})")
    if res["history"]:
        for h in res["history"]:
            if h["epoch"] in (1, 5, 10, 15, n_epochs) or h["epoch"] == len(res["history"]):
                print(f"  - Epoch {int(h['epoch']):>2d} | Recall@{k}: {h['recall']:.4f}, NDCG@{k}: {h['ndcg']:.4f}")
        print(f"  => 최종 BPR(균등) | Recall@{k}: {res['final_recall']:.4f}, NDCG@{k}: {res['final_ndcg']:.4f}")
    else:
        print("  - split='train' 모드: 평가용 test 데이터 없음 (학습 완료)")
    if res["plot_path"]:
        print(f"  - 시각화 저장: {res['plot_path']}")
    return res
