from pathlib import Path
from typing import Any, Literal

import pandas as pd

from ..services.service_P5 import run_p5_popularity_bpr_and_compare


def solve(
    df_problem: pd.DataFrame,
    split: Literal["train", "test", "all"] = "all",
    p1_res: dict[str, Any] | None = None,
    p3_res: dict[str, Any] | None = None,
    p4_res: dict[str, Any] | None = None,
    d: int | None = None,
    lr: float | None = None,
    reg: float | None = None,
    n_epochs: int | None = None,
    k: int = 10,
    seed: int | None = None,
    batch_size: int | None = None,
    output_dir: Path | str | None = None,
    save_plot: bool = True,
) -> dict[str, Any]:
    """문제 5: BPR(인기 비례 음성 샘플링) 학습 및 4개 모델 Recall@10, NDCG@10 표 비교."""
    data = p1_res["data"] if p1_res else None
    p4_params = p4_res["params"] if p4_res else {}
    eff_d = int(d if d is not None else p4_params.get("d", 32))
    eff_lr = float(lr if lr is not None else p4_params.get("lr", 0.05))
    eff_reg = float(reg if reg is not None else p4_params.get("reg", 0.01))
    eff_epochs = int(n_epochs if n_epochs is not None else p4_params.get("n_epochs", 20))
    eff_seed = int(seed if seed is not None else p4_params.get("seed", 42))
    eff_batch = int(batch_size if batch_size is not None else p4_params.get("batch_size", 512))

    pop_metrics = (
        (p1_res["popularity_recall"], p1_res["popularity_ndcg"])
        if p1_res is not None
        else None
    )
    bpr_uniform_metrics = (
        (p4_res["final_recall"], p4_res["final_ndcg"])
        if p4_res is not None
        else None
    )

    res = run_p5_popularity_bpr_and_compare(
        df_problem=df_problem,
        split=split,
        data=data,
        popularity_metrics=pop_metrics,
        best_cmf_info=p3_res,
        bpr_uniform_metrics=bpr_uniform_metrics,
        d=eff_d,
        lr=eff_lr,
        reg=eff_reg,
        n_epochs=eff_epochs,
        k=k,
        seed=eff_seed,
        batch_size=eff_batch,
        output_dir=output_dir,
        save_plot=save_plot,
    )
    print(f"\n[문제 5] BPR (인기 비례 음성 샘플링) 및 모델 비교 (split={split}, d={eff_d}, η={eff_lr}, λ={eff_reg}, epochs={eff_epochs})")
    if not res["comparison_df"].empty:
        print(res["comparison_df"].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    else:
        print("  - split='train' 모드: 평가용 test 데이터 없음 (학습 완료)")
    if res["plot_path"]:
        print(f"  - 시각화 저장: {res['plot_path']}")
    return res
