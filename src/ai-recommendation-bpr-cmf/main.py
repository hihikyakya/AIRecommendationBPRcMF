import argparse
import importlib
from pathlib import Path
import sys
from typing import Any, Literal

if __package__ in (None, ""):
    _src_dir = str(Path(__file__).resolve().parents[1])
    if _src_dir not in sys.path:
        sys.path.insert(0, _src_dir)
    importlib.import_module("ai-recommendation-bpr-cmf")
    __package__ = "ai-recommendation-bpr-cmf"

from .repos import P1, P2, P3, P4, P5
from .repos.parser import parse_data


def main(
    path: Path | str | None = None,
    split: Literal["train", "test", "all"] = "all",
) -> dict[str, Any]:
    """추천시스템 cMF & BPR 레포트 과제(문제 1~5) 전체 파이프라인을 실행합니다."""
    df_problem = parse_data(path)
    p1_res = P1.solve(df_problem, split)
    p2_res = P2.solve(df_problem, split, p1_res=p1_res)
    p3_res = P3.solve(df_problem, split, p1_res=p1_res, p2_res=p2_res)
    p4_res = P4.solve(df_problem, split, p1_res=p1_res)
    p5_res = P5.solve(df_problem, split, p1_res=p1_res, p3_res=p3_res, p4_res=p4_res)
    return {
        "P1": p1_res,
        "P2": p2_res,
        "P3": p3_res,
        "P4": p4_res,
        "P5": p5_res,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="MovieLens 1M cMF & BPR 추천시스템 레포트 과제 실행"
    )
    parser.add_argument(
        "--path",
        type=str,
        default=None,
        help="movielens_1m_eval.csv 경로 (생략 시 기본 resources/dataset 경로 사용)",
    )
    parser.add_argument(
        "--split",
        choices=["train", "test", "all"],
        default="all",
        help="실행 split 모드: all(train 학습+test 평가, 기본값), train(train만 학습), test(학습 데이터 부재로 오류)",
    )
    args = parser.parse_args()
    main(path=args.path, split=args.split)
