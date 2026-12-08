import argparse
from typing import Literal

from .repos.parser import parse_data
from .repos import P1, P2, P3, P4, P5


def main(path, split:Literal["train","test","all"]):
    df_problem = parse_data(path)
    P1.solve(df_problem,split)
    P2.solve(df_problem,split)
    P3.solve(df_problem,split)
    P4.solve(df_problem,split)
    P5.solve(df_problem,split)


if __name__ == "__main__":
    main(path, split)
