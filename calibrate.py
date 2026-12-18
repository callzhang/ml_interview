"""仅在本地使用。按实际试卷运行面试方指定的参考答案，导出四项聚合收益。"""
import argparse
from pathlib import Path
from runpy import run_path

from score_v2 import evaluate


def calibration(report):
    if not all(low < mid < high for low, mid, high in
               zip(report.random_means, report.fixed_means, report.player_means)):
        raise ValueError("本卷至少一个场景的三档收益没有依次递增。请复核策略或增加样本。")
    return report.fingerprint + ":" + ",".join(str(float(x)) for x in report.player_means)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solution", type=Path, help="受信任的本地参考文件，需单独定义 MyPlay")
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument("--repeats", type=int, default=64)
    args = parser.parse_args()
    reference = run_path(str(args.solution))["MyPlay"]
    result = evaluate(reference, seed=args.seed, repeats=args.repeats)
    print(f"EXAM_SEED = {args.seed}")
    print(f'EXAM_STANDARD = "{calibration(result)}"')
