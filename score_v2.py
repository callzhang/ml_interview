"""老虎机面试题的V2 评测器。只依赖 NumPy。运行 python score_v2.py 查看对照结果。

原项目已定义 MyPlay 后调用
    from score_v2 import evaluate
    report = evaluate(MyPlay, seed=42)
    from grading import grade
    print(grade(report))

协议沿用 MyPlay(casino, total_play)，每次 play() 恰好调用一次
casino.play_machine(machine_id)。编号从 0 到 total_play-1。每局独立初始化。
seed 固定题目。若选手自行使用随机数，需另行固定策略的随机种子以复现实验。
评测器只返回报告。线上接收和发送由 slot_machine.py 负责。
"""
from dataclasses import dataclass
from hashlib import sha256
from math import sqrt, isqrt
from operator import index
import numpy as np

FAMILIES = ("均匀", "泊松", "指数", "稀有高奖")
HORIZONS = (120, 400, 1000)


def _draw(rng, family, n):
    # 每局抽一套参数，局内不同机器独立同分布。金额均在 0 到 100 内。
    if family == "均匀":
        return rng.integers(0, 101, size=n)
    if family == "泊松":
        lam = int(rng.integers(10, 121))
        return np.clip(rng.poisson(lam, n) - lam // 2, 0, 100)
    if family == "指数":
        return np.minimum(rng.exponential(rng.uniform(8, 20), n), 100).astype(int)
    if family == "稀有高奖":
        return np.where(rng.random(n) < rng.uniform(.005, .03), 100, 10)
    raise ValueError(f"未知环境 {family}")


class _Casino:
    def __init__(self, tape):
        self._tape = tape
        self._seen = {}
        self._calls = 0
        self._total = 0

    def play_machine(self, machine_id):
        mid = index(machine_id)
        if not 0 <= mid < len(self._tape):
            raise ValueError(f"机器编号越界 {mid}")
        # 第 k 台新机器得到序列的第 k 个值，重复选择不消费新样本。
        # 独立同分布的前提下，这和预先赋值等价，且能消除编号选择带来的运气。
        if mid not in self._seen:
            self._seen[mid] = int(self._tape[len(self._seen)])
        reward = self._seen[mid]
        self._calls += 1
        self._total += reward
        return reward


def _play(factory, tape):
    n = len(tape)
    casino = _Casino(tape)
    player = factory(casino, n)
    if casino._calls:
        raise ValueError("构造函数中不能试玩")
    for t in range(n):
        player.play()
        if casino._calls != t + 1:
            raise ValueError(f"第 {t+1} 步必须且只能选择一次机器")
    return casino._total


def _reference(tape):
    k = max(1, len(tape) * 15 // 100)
    return int(tape[:k].sum()) + (len(tape) - k) * int(tape[:k].max())


@dataclass(frozen=True)
class Report:
    seed: int
    games: int
    coins_per_100: float
    reference_per_100: float
    gain: float
    low: float
    high: float
    by_family: dict
    fingerprint: str
    player_means: tuple
    fixed_means: tuple
    random_means: tuple

    @property
    def without_best(self):
        """去掉表现最好的场景后的增益，仅供面试复盘，不参与总分。"""
        values = list(self.by_family.values())
        return (sum(values) - max(values)) / (len(values) - 1)

    def __str__(self):
        parts = "  ".join(f"{name} {v:+.1f}" for name, v in self.by_family.items())
        return (f"每百次相对固定探索 15% 的增益 {self.gain:+.1f} 枚，"
                f"近似 95% 区间 [{self.low:+.1f}, {self.high:+.1f}]\n{parts}\n"
                f"去掉最强场景后的平均增益 {self.without_best:+.1f} 枚（仅供复盘）")


def evaluate(player_factory, *, seed=42, repeats=64, on_progress=None):
    """每种分布和局长组合有 repeats 个独立样本。各组合等权，完整跑完再评分。
    近似区间用分层配对均值的标准误计算，描述相对于固定 15% 基准的波动。
    它不是不同考生之间差异的区间。正式评测请使用独立于调试题的种子。
    """
    if repeats < 2:
        raise ValueError("每个组合至少需要两局，建议使用 64 局以上")
    shape = (len(FAMILIES), len(HORIZONS), repeats)
    mine, ref = np.empty(shape), np.empty(shape)
    # 指纹绑定分布、局长、样本数与实际收益序列，避免对其他试卷套用同一份标准。
    digest = sha256(repr((FAMILIES, HORIZONS, repeats)).encode())
    random_rewards = np.empty(shape)
    tasks = []
    for f, name in enumerate(FAMILIES):
        for h, n in enumerate(HORIZONS):
            rng = np.random.default_rng([seed, f, n])
            for j in range(repeats):
                tape = _draw(rng, name, n)
                digest.update(tape.astype("uint8").tobytes())
                # 随机不重复地试遍所有机器，平均收益不受选择次序影响。
                random_rewards[f, h, j] = 100 * int(tape.sum()) / n
                ref[f, h, j] = 100 * _reference(tape) / n
                tasks.append(((f, h, j), tape))
    # 混合场景顺序，避免策略仅凭局号判断分布。独立生成器不受选手随机调用影响。
    np.random.default_rng([seed, 9949]).shuffle(tasks)
    for done, (position, tape) in enumerate(tasks, 1):
        mine[position] = 100 * _play(player_factory, tape) / len(tape)
        if on_progress and (done % repeats == 0 or done == len(tasks)):
            on_progress(done, len(tasks))
    diff = mine - ref
    groups = len(FAMILIES) * len(HORIZONS)
    se = sqrt(diff.var(axis=2, ddof=1).sum() / repeats) / groups
    gain = float(diff.mean())
    return Report(seed, diff.size, float(mine.mean()), float(ref.mean()),
                  gain, gain - 1.96 * se, gain + 1.96 * se,
                  {name: float(diff[f].mean()) for f, name in enumerate(FAMILIES)},
                  digest.hexdigest()[:20],
                  tuple(mine.mean(axis=(1, 2))), tuple(ref.mean(axis=(1, 2))),
                  tuple(random_rewards.mean(axis=(1, 2))))


# 以下仅为本地对照策略。选手的 MyPlay 无需继承这些类。
class Fixed:
    def __init__(self, casino, total_play, ratio=None):
        self.casino = casino
        self.k = isqrt(total_play) if ratio is None else max(1, total_play * ratio // 100)
        self.best, self.mid, self.t = -1, 0, 0

    def play(self):
        mid = self.t if self.t < self.k else self.mid
        x = self.casino.play_machine(mid)
        if x > self.best:
            self.best, self.mid = x, mid
        self.t += 1


class Adaptive:
    """示例启发式算法。至少看 10 台，发现突出高值时停下。
    样本无变化时继续探索，有变化时通常最多探索四分之一。
    """
    def __init__(self, casino, total_play):
        self.casino, self.n = casino, total_play
        self.best, self.mid, self.t = -1, 0, 0
        self.mean, self.m2, self.stop = 0., 0., False

    def play(self):
        if self.stop:
            self.casino.play_machine(self.mid)
            return
        x = self.casino.play_machine(self.t)
        if x > self.best:
            self.best, self.mid = x, self.t
        self.t += 1
        delta = x - self.mean
        self.mean += delta / self.t
        self.m2 += delta * (x - self.mean)
        if self.t >= 10 and self.m2 > 0:
            self.stop = (self.best >= self.mean + 2.4 * sqrt(self.m2 / self.t)
                         or self.t >= self.n // 4)


if __name__ == "__main__":
    from functools import partial
    from grading import grade
    for label, factory in [("探索 √n", Fixed), ("探索 10%", partial(Fixed, ratio=10)),
                           ("探索 15%", partial(Fixed, ratio=15)),
                           ("探索 20%", partial(Fixed, ratio=20)), ("自适应", Adaptive)]:
        report = evaluate(factory)
        print(label, grade(report), report, sep="\n")
