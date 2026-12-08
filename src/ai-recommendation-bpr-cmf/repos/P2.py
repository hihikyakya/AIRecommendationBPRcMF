from pathlib import Path
from typing import Any, Literal

import pandas as pd

from ..services.service_P2 import run_p2_cmf


def solve(
    df_problem: pd.DataFrame,
    split: Literal["train", "test", "all"] = "all",
    p1_res: dict[str, Any] | None = None,
    d: int = 32,
    reg: float = 10.0,
    alpha: float = 5.0,
    n_iters: int = 15,
    k: int = 10,
    seed: int = 42,
    output_dir: Path | str | None = None,
    save_plot: bool = True,
) -> dict[str, Any]:
    """문제 2: ALS로 cMF 학습 후 인기 추천과 Recall@10, NDCG@10 비교."""
    data = p1_res["data"] if p1_res else None
    pop_metrics = (
        (p1_res["popularity_recall"], p1_res["popularity_ndcg"])
        if p1_res is not None
        else None
    )
    res = run_p2_cmf(
        df_problem=df_problem,
        split=split,
        data=data,
        popularity_metrics=pop_metrics,
        d=d,
        reg=reg,
        alpha=alpha,
        n_iters=n_iters,
        k=k,
        seed=seed,
        output_dir=output_dir,
        save_plot=save_plot,
    )
    print(f"\n[문제 2] cMF 학습 (split={split}, d={d}, λ={reg}, α={alpha}, iters={n_iters})")
    if res["cmf_recall"] is not None and res["cmf_ndcg"] is not None:
        print(f"  - cMF | Recall@{k}: {res['cmf_recall']:.4f}, NDCG@{k}: {res['cmf_ndcg']:.4f}")
        if pop_metrics is not None and pop_metrics[0] is not None and pop_metrics[1] is not None:
            print(
                f"  - 인기 추천 대비 변화 | ΔRecall@{k}: {res['cmf_recall'] - pop_metrics[0]:+.4f}, "
                f"ΔNDCG@{k}: {res['cmf_ndcg'] - pop_metrics[1]:+.4f}"
            )
    else:
        print("  - cMF | split='train' 모드: 평가용 test 데이터 없음 (학습 완료)")
    if res["plot_path"]:
        print(f"  - 시각화 저장: {res['plot_path']}")
    return res
