"""在线考试入口。评分的计算和离线复现见 score_v2.py。"""
from datetime import datetime
from hashlib import sha256

import pandas as pd
import streamlit as st

from score_v2 import evaluate
from grading import grade
from utils import get_db, upload_record
from robot import DeliveryError

PRACTICE_SEED = 42
EXAM_SEED = int(st.secrets.get("EXAM_SEED", 20261218))
EXAM_STANDARD = st.secrets.get("EXAM_STANDARD")
if EXAM_SEED < 0 or EXAM_SEED == PRACTICE_SEED:
    st.error("请将 EXAM_SEED 设为非负整数，且与试跑种子 42 不同。")
    st.stop()

if EXAM_SEED != 20261218 and not EXAM_STANDARD:
    st.error("当前正式卷缺少满分标准，请联系管理员用 calibrate.py 生成 EXAM_STANDARD。")
    st.stop()

st.title('老虎机策略挑战')
st.caption('算法工程师在线测试 · V2.1')
if 'db' not in st.session_state:
    db = get_db()
    st.session_state['db'] = db


def change_account():
    for field in ('answer', 'trial', 'submission', 'myname'):
        st.session_state.pop(field, None)


key = st.text_input('请输入访问码，没有访问码请找 HR 询问。', on_change=change_account)

if key:
    access_data = st.session_state['db'].query('访问码==@key')
    if len(access_data) == 0:
        st.warning('未授权，请重试！')
        st.stop()
    myname = access_data['姓名'].iloc[0]
    st.session_state['myname'] = myname
    dates = access_data.get('截止日期', access_data.get('截止时间'))
    expiration = pd.to_datetime(dates.iloc[0], errors="coerce") if dates is not None else pd.NaT
    if pd.isna(expiration):
        st.error("请联系 HR 核对截止日期。")
        st.stop()
    expiration = expiration.date()
    if datetime.now().date() > expiration:
        st.info(f'{myname}，本账户已截止，请联系HR。')
        st.stop()
    elif key == 'stardust2017':
        st.warning(f' **管理员欢迎您！** 您可以访问[表格](https://docs.google.com/spreadsheets/d/1fulK_LYWk2zHMo4qjzdUQNif_2VyzVJFH9Xb-XXzxB0/edit?pli=1&gid=0#gid=0)修改登录，或修改代码[Github](https://github.com/callzhang/ml_interview)')
    else:
        st.info(f'{myname}，欢迎您！您的截止日期为：{expiration}')
else:
    st.stop()

sample_code = '''
import scipy, statsmodels, sklearn, pandas as pd, numpy as np
class CasinoPlay:
    def __init__(self, casino, total_play): 
        self.casino = casino # 赌场实例
        self.total_play = total_play # 总共可以尝试的次数
        self.played = 0
        self.observed = []

    def play(self): # 系统会调用`total_play`次本函数执行策略，每次需要调用`play_machine(machine_id)`选择机器
        self.played += 1
        # 随机选择一个机器ID (0 到 total_play-1)
        machine_id = np.random.randint(0, self.total_play)
        reward = self.casino.play_machine(machine_id)
        self.observed.append(reward)
        return

'''

starter = """class MyPlay(CasinoPlay):
    def play(self):
        # 每一步选择一台机器。请替换下面的固定选择策略。
        machine_id = 0
        reward = self.casino.play_machine(machine_id)
        self.observed.append(reward)
        self.played += 1
"""


def run_exam(source, *, formal):
    bar = st.progress(0, text="正在加载策略…")

    def progress(done, total):
        bar.progress(done / total, text=f"已完成 {done} / {total} 局")

    try:
        scope = {"__name__": "candidate"}
        exec(sample_code, scope)
        exec(compile(source, "MyPlay.py", "exec"), scope)
        cls = scope.get("MyPlay")
        if not isinstance(cls, type) or not callable(getattr(cls, "play", None)):
            raise ValueError("请定义 MyPlay 类和 play(self) 方法。")
        report = evaluate(cls, seed=EXAM_SEED if formal else PRACTICE_SEED,
                          repeats=64 if formal else 4, on_progress=progress)
        return report, grade(report, EXAM_STANDARD if formal else None)
    except Exception as exc:
        st.error(f"评测未完成。{type(exc).__name__} · {exc}")
        return None
    finally:
        bar.empty()


def show_report(report, marks, *, formal):
    st.subheader("正式成绩" if formal else "试跑结果")
    left, middle, right = st.columns(3)
    left.metric("综合成绩" if formal else "试跑估分", f"{marks.score:.2f} / 100")
    middle.metric("每百次收益", f"{report.coins_per_100:,.1f}")
    right.metric("较 60 分基准", f"{report.gain:+,.1f} 枚")
    if formal:
        st.caption(f"共 {report.games} 局。相对 60 分基准，每百次金币增益的近似 95% 置信区间为 "
                   f"[{report.low:+.1f}, {report.high:+.1f}] 枚。")
    else:
        st.caption("每种分布和局长组合只试跑 4 局，正式成绩另算。")
    st.table(pd.DataFrame({
        "分场景成绩": marks.points,
        "每百次收益": dict(zip(marks.points, report.player_means)),
        "满分参考收益": dict(zip(marks.points, marks.targets)),
        "与满分参考差值": marks.margins,
    }).round(2))
    st.caption("每种场景最多 100 分。收益差值保留超过满分参考的部分，单位为每百次金币。")


def build_record(report, marks, source, digest):
    return (f"# 新的算法提交（{myname}）\n\n## 平均成绩 · 正式评测 V2.1\n试卷 {report.fingerprint} · 代码 {digest[:12]} · {report.games} 局\n"
            f"{marks}\n\n## 游戏记录\n每百次收益 {report.coins_per_100:.1f} 枚，60 分基准 {report.reference_per_100:.1f} 枚\n"
            f"{report}\n\n## 策略代码\n```python\n{source}\n```\n")


def deliver(submission):
    try:
        upload_record(myname, submission["record"])
    except DeliveryError as exc:
        submission["error"] = str(exc)
    except Exception as exc:
        submission["error"] = f"提交异常（{type(exc).__name__}），送达状态未知"
    else:
        submission.pop("error", None)
        submission["sent"] = True


st.subheader("任务")
st.markdown("""
每局有 **120、400 或 1000** 次机会。每台机器的收益为 0 到 100 的整数，首次选择时揭晓，此后保持不变。
同一局的不同机器独立同分布。各局可能采用均匀、泊松、指数或稀有高奖分布。策略事先不知道本局的分布和参数。

请争取在四种分布下都取得尽可能高的每百次收益。每步调用一次 `self.casino.play_machine(machine_id)`，
编号从 0 到 `self.total_play - 1`。系统会为每局重新创建 `MyPlay`，并调用 `play()` 共 `total_play` 次。
""")
with st.expander("评分方式与可用的基类"):
    st.write("每种分布先按局长折算为每百次收益，再对各局取平均。试遍所有机器为 0 分，"
             "先探索 15% 再重复选择最优机器为 60 分，达到滚动规划参考答案的收益为 100 分。"
             "两段之间线性计分，每个场景限制在 0 到 100 分，四个场景等权。")
    st.write("考生和参考策略按探索顺序获得相同的新机器收益。试跑与正式评测使用不同试卷。")
    st.write("只使用本局观察到的收益和剩余次数做决策。若使用随机策略，建议自行固定随机种子。")
    st.code(sample_code, language="python")

source = st.text_area("策略代码", starter, key="answer", height=280)
digest = sha256(source.encode()).hexdigest()
paper = sha256(f"V2.1-{EXAM_SEED}-{EXAM_STANDARD}".encode()).hexdigest()[:12]
identity = (key, str(myname), digest, paper)
state = st.session_state
trial = state.get("trial")
if trial and trial["identity"] != identity:
    state.pop("trial")
    trial = None

if st.button("试跑策略 · 48 局", type="primary"):
    state.pop("trial", None)
    trial = None
    result = run_exam(source, formal=False)
    if result is not None:
        trial = {"identity": identity, "report": result[0], "marks": result[1]}
        state["trial"] = trial

if trial:
    show_report(trial["report"], trial["marks"], formal=False)

st.divider()
st.subheader("正式提交")
st.write("请先试跑当前代码。点击提交后，将使用另一套试卷评测 768 局，并将成绩和本次代码发送给面试方。")
last = state.get("submission")
current = last is not None and last["identity"] == identity
submit = st.button("提交策略并正式评测", disabled=not trial or current)
if submit and trial and not current:
    result = run_exam(source, formal=True)
    if result is not None:
        report, marks = result
        last = {"identity": identity, "report": report, "marks": marks, "sent": False,
                "record": build_record(report, marks, source, digest)}
        state["submission"] = last
        deliver(last)
        st.rerun()

if current:
    show_report(last["report"], last["marks"], formal=True)
    if not last["sent"]:
        st.warning(f"评测已完成。{last.get('error', '送达状态未知')}。请下载记录并核对群消息，重试不会重新评分。")
        if st.button("重试发送原记录"):
            deliver(last)
            st.rerun()
    if last["sent"]:
        st.success("正式成绩和代码已提交。")
    st.download_button("下载正式记录", last["record"], file_name="策略评测记录.md", mime="text/markdown")
