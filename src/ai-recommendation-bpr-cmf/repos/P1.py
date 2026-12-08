from pathlib import Path
from typing import Any, Literal

import pandas as pd

from ..services.service_P1 import run_p1_implicit_and_popularity


def solve(
    df_problem: pd.DataFrame,
    split: Literal["train", "test", "all"] = "all",
    alpha: float = 1.0,
    k: int = 10,
    output_dir: Path | str | None = None,
    save_plot: bool = True,
) -> dict[str, Any]:
    """문제 1: implicit 데이터(p, c) 변환 및 인기 추천 Recall@10, NDCG@10 계산."""
    res = run_p1_implicit_and_popularity(
        df_problem=df_problem,
        split=split,
        alpha=alpha,
        k=k,
        output_dir=output_dir,
        save_plot=save_plot,
    )
    print(f"\n[문제 1] Implicit 데이터 변환 및 인기 추천 (split={split}, alpha={alpha})")
    print(f"  - 전체 유저 수: {res['n_users']:,}, 전체 아이템 수: {res['n_items']:,}")
    print(f"  - 선호 p=1 칸 수: {res['n_pos_cells']:,}")
    print(f"  - 선호 p=0 칸 수: {res['n_neg_cells']:,}")
    print(f"  - 확신 c (1 + {alpha}*r) 관측 셀 평균: {res['c_pos_mean']:.4f}, 전체 평균: {res['c_mean']:.4f}")
    if res["popularity_recall"] is not None and res["popularity_ndcg"] is not None:
        print(
            f"  - 인기 추천 (Popularity) | Recall@{k}: {res['popularity_recall']:.4f}, "
            f"NDCG@{k}: {res['popularity_ndcg']:.4f}"
        )
    else:
        print("  - 인기 추천 (Popularity) | split='train' 모드: 평가용 test 데이터 없음 (생략)")
    if res["plot_path"]:
        print(f"  - 시각화 저장: {res['plot_path']}")
    return res
