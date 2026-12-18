"""按场景校准的百分制。只保留参考答案的卷面汇总，不发布参考策略。"""
from dataclasses import dataclass
from math import isfinite
from statistics import mean

from score_v2 import FAMILIES, Report

# 滚动规划参考答案在各试卷的每百次平均收益，顺序同 FAMILIES。
# 试跑 42 × 4、正式 20261218 × 64、离线示例 42 × 64。
STANDARDS = {
    "91fc1369bc1482ddc4fb": (9447.205555555556, 4683.444444444444, 6475.352777777777, 7956.25),
    "122ac1b471e064a841d4": (9506.592795138888, 5129.694704861111, 5980.688107638889, 7951.2578125),
    "6a503fa7290b8fd5e738": (9534.443229166667, 4885.996788194444, 5835.219010416667, 8184.7421875),
}


def _points(value, low, mid, high):
    if not all(map(isfinite, (value, low, mid, high))) or not 0 <= low < mid < high <= 10000:
        raise ValueError("三个评分参考收益必须有限、在有效范围内且严格递增。")
    if value >= high:
        return 100.0
    if value <= low:
        return 0.0
    if value >= mid:
        return 60 + 40 * (value - mid) / (high - mid)
    return 60 * (value - low) / (mid - low)


@dataclass(frozen=True)
class Grade:
    score: float
    points: dict
    targets: tuple
    margins: dict

    def __str__(self):
        lines = [f"综合成绩 {self.score:.2f} / 100", "场景 · 分数 · 每百次较满分参考多得金币"]
        lines.extend(f"{name} · {self.points[name]:.2f} · {self.margins[name]:+.1f}"
                     for name in FAMILIES)
        return "\n".join(lines)


def grade(report: Report, standard=None) -> Grade:
    """先按分布汇总三个局长的收益，再归一化。每个分布占 25%，保留未截断的差值。"""
    if standard is None:
        targets = STANDARDS.get(report.fingerprint)
        if targets is None:
            raise ValueError("当前试卷尚未校准。请用 calibrate.py 生成 EXAM_STANDARD。")
    else:
        try:
            digest, values = standard.split(":")
            targets = tuple(map(float, values.split(",")))
        except (AttributeError, ValueError) as exc:
            raise ValueError("EXAM_STANDARD 格式错误，请重新校准。") from exc
        if digest != report.fingerprint or len(targets) != len(FAMILIES):
            raise ValueError("满分标准与本次试卷不匹配，请核对 EXAM_SEED 和 EXAM_STANDARD。")
    points, margins = {}, {}
    for i, name in enumerate(FAMILIES):
        value = float(report.player_means[i])
        points[name] = _points(value, float(report.random_means[i]),
                               float(report.fixed_means[i]), targets[i])
        margins[name] = value - targets[i]
    return Grade(mean(points.values()), points, targets, margins)
