from pathlib import Path
from typing import Any, Literal, Sequence

import pandas as pd

from ..services.service_P3 import run_p3_alpha_comparison


def solve(
    df_problem: pd.DataFrame,
    split: Literal["train", "test", "all"] = "all",
    p1_res: dict[str, Any] | None = None,
    p2_res: dict[str, Any] | None = None,
    alphas: Sequence[float] = (0.0, 1.0, 5.0, 10.0, 20.0, 40.0),
    d: int | None = None,
    reg: float | None = None,
    n_iters: int | None = None,
    k: int = 10,
    seed: int = 42,
    output_dir: Path | str | None = None,
    save_plot: bool = True,
) -> dict[str, Any]:
    """문제 3: 문제 2의 설정에서 α만 바꾸어 cMF 학습 및 Recall@10, NDCG@10 비교."""
    data = p1_res["data"] if p1_res else None
    p2_params = p2_res["params"] if p2_res else {}
    eff_d = int(d if d is not None else p2_params.get("d", 32))
    eff_reg = float(reg if reg is not None else p2_params.get("reg", 10.0))
    eff_iters = int(n_iters if n_iters is not None else p2_params.get("n_iters", 15))
    eff_seed = int(p2_params.get("seed", seed))

    res = run_p3_alpha_comparison(
        df_problem=df_problem,
        split=split,
        data=data,
        alphas=alphas,
        d=eff_d,
        reg=eff_reg,
        n_iters=eff_iters,
        k=k,
        seed=eff_seed,
        output_dir=output_dir,
        save_plot=save_plot,
    )
    print(f"\n[문제 3] cMF α 비교 (split={split}, d={eff_d}, λ={eff_reg}, iters={eff_iters})")
    if res["best_alpha"] is not None:
        for row in res["results"]:
            print(f"  - α={row['alpha']:>4.1f} | Recall@{k}: {row['recall']:.4f}, NDCG@{k}: {row['ndcg']:.4f}")
        print(
            f"  => 최고 NDCG@{k}: α={res['best_alpha']} "
            f"(Recall@{k}={res['best_recall']:.4f}, NDCG@{k}={res['best_ndcg']:.4f})"
        )
    else:
        print("  - split='train' 모드: 평가용 test 데이터 없음 (α별 학습 완료)")
    if res["plot_path"]:
        print(f"  - 시각화 저장: {res['plot_path']}")
    return res
