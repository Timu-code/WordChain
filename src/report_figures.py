"""보고서 그림을 results/*.md의 표(그림 1~5, 10, 11)와 runs/*/eval.jsonl(그림 7~9)에서 읽어 results/figures/에 그린다.

사용: python src/report_figures.py
그림 1 실험 ① 최적해 상대 승률, 2 관측별 승리 수 선택, 3 학습 스텝에 따른 변화, 4 선공·후공 격차,
5 보상 크기(λ)에 따른 편향과 승률, 7~9 학습 곡선(실험 ①, 실험 ④ 35·69단어),
10 실험 ③ 두음법칙에 따른 구조, 11 관측 압축 비교.

스타일: 파스텔 채우기 + 같은 계열의 진한 테두리, 모든 막대에 값, 가는 가로 격자만, 왼쪽 정렬 제목과 회색 부제.
같은 대상(설정·관측·어휘)은 모든 그림에서 같은 색을 쓴다.
"""
import glob
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

from env import ROOT

RES = os.path.join(ROOT, "results")
OUT = os.path.join(RES, "figures")

# ---- 색과 글꼴 ----
PALETTE = {                     # 이름: (채우기, 테두리)
    "blue": ("#9ec5f4", "#3f7fcc"), "orange": ("#f8b596", "#d9673a"), "green": ("#93d9bf", "#2f9e74"),
    "yellow": ("#f5d27e", "#b98a1c"), "pink": ("#f1a6c4", "#cf5f8c"), "gray": ("#d3d2cc", "#8a8983"),
}
AGG, USED = PALETTE["blue"], PALETTE["orange"]            # 집계 관측 / 사용 여부 포함
EXP1 = {"exp1_R": PALETTE["blue"], "exp1_P": PALETTE["green"], "exp1_B": PALETTE["yellow"], "exp1_M": PALETTE["pink"]}
LAM = {"s00": PALETTE["blue"], "s05": PALETTE["green"], "s20": PALETTE["pink"]}
VOCAB = {"35": PALETTE["blue"], "69": PALETTE["orange"]}
TEXT, TEXT_SOFT, GRID, SURFACE = "#1f1f1d", "#5f5e5a", "#ecebe7", "#ffffff"
plt.rcParams["font.family"] = ["NanumGothic", "Malgun Gothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
PCT = FuncFormatter(lambda v, _: f"{v:.0f}%")


# ---- 표 읽기 ----
def rows(fname, last=False):
    """마크다운 표의 행들을 {첫 칸: [칸들]}로 읽는다. 같은 이름이 여러 표에 나오면 처음 것(last=True면 마지막 표의 것)."""
    out = {}
    for line in open(os.path.join(RES, fname), encoding="utf-8"):
        if line.startswith("|") and not line.startswith("|---"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if last or cells[0] not in out:
                out[cells[0]] = cells
    return out


def ms(cell):
    """'26.8 ± 4.9' -> (26.8, 4.9), '81.3' -> (81.3, 0)."""
    nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", cell)]
    return (nums[0], nums[1] if len(nums) > 1 and "±" in cell else 0.0)


def curves(name):
    """runs/<name>/seed*/eval.jsonl -> (스텝, {상대: (평균, 표준편차)}) 단위 %."""
    runs = [[json.loads(l) for l in open(p, encoding="utf-8")] for p in sorted(glob.glob(os.path.join(ROOT, "runs", name, "seed*", "eval.jsonl")))]
    steps = [r["steps"] for r in runs[0]]
    out = {}
    for opp in ("random", "greedy", "killer"):
        ys = 100 * np.array([[r[opp] for r in rs] for rs in runs])
        out[opp] = (ys.mean(0), ys.std(0))
    return np.array(steps), out, len(runs)


# ---- 공통 스타일 ----
def style_axes(ax, ylim=None, yticks=None, pct=True):
    """가는 회색 가로 격자만 남기고 위·오른쪽 테두리를 없앤다."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.tick_params(colors=TEXT_SOFT, length=0, labelsize=11)
    if pct:
        ax.yaxis.set_major_formatter(PCT)
    if ylim:
        ax.set_ylim(*ylim)
    if yticks is not None:
        ax.set_yticks(yticks)


def bars(ax, xs, vals, errs, color, width, label=None, fmt="{:.1f}", fs=11):
    """파스텔 막대 + 진한 테두리 + 오차 막대 + 값(오차 막대 위)."""
    b = ax.bar(xs, vals, width=width, color=color[0], edgecolor=color[1], linewidth=1.4, label=label,
               yerr=errs if any(e > 0 for e in errs) else None, capsize=4, error_kw={"ecolor": TEXT_SOFT, "elinewidth": 1})
    lo, hi = ax.get_ylim()
    for x, v, e in zip(xs, vals, errs):
        ax.text(x, v + e + (hi - lo) * 0.015, fmt.format(v), ha="center", va="bottom", fontsize=fs, fontweight="bold", color=TEXT)
    return b


def finish(fig, name, title, subtitle, legend_ax=None, ncol=4):
    """legend_ax를 주면 그 축의 범례를 그림 아래 전체 폭에 둔다(칸이 좁아지거나 겹치지 않게)."""
    fig.suptitle(title, x=0.02, y=0.975, ha="left", fontsize=17, fontweight="bold", color=TEXT)
    fig.text(0.02, 0.885, subtitle, ha="left", fontsize=11, color=TEXT_SOFT)
    bottom = 0
    if legend_ax is not None:
        h, l = legend_ax.get_legend_handles_labels()
        fig.legend(h, l, frameon=False, ncol=ncol, loc="lower center", bbox_to_anchor=(0.5, 0.01), labelcolor=TEXT, fontsize=12)
        bottom = 0.08
    fig.tight_layout(rect=(0, bottom, 1, 0.86))
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    print("저장:", os.path.relpath(path, ROOT))


def upper_bound(ax, x_right, y=50, text="이론 상한 약 50%"):
    ax.axhline(y, ls="--", color=TEXT_SOFT, lw=1)
    ax.text(x_right, y + 1, text, ha="right", va="bottom", fontsize=10, color=TEXT_SOFT)


# ---- 그림 ----
def fig1():
    r = rows("minimax_eval.md")
    order = [("exp1_R", "R\n무작위만"), ("exp1_P", "P\n자기 정책만"), ("exp1_B", "B\n규칙 기반만"), ("exp1_M", "M\n자기 정책 +\n규칙 기반")]
    fig, ax = plt.subplots(figsize=(8, 5.2))
    style_axes(ax, ylim=(0, 62), yticks=[0, 10, 20, 30, 40, 50])
    for i, (n, _) in enumerate(order):
        m, s = ms(r[n][4])
        bars(ax, [i], [m], [s], EXP1[n], 0.6)
    upper_bound(ax, 3.4)
    ax.axvline(1.5, color=GRID, lw=1.5, ls="--")
    ax.text(0.5, 57, "규칙 기반 상대 없음", ha="center", fontsize=11, color=TEXT_SOFT)
    ax.text(2.5, 57, "규칙 기반 상대 있음", ha="center", fontsize=11, color=TEXT_SOFT)
    ax.set_xticks(range(4), [l for _, l in order], color=TEXT, fontsize=11.5, fontweight="bold")
    ax.set_ylabel("최적해 상대 승률", color=TEXT_SOFT, fontsize=12)
    finish(fig, "fig1_exp1_minimax.png", "학습 상대 구성별 최적해 상대 승률",
           "실험 ① · 35단어 · 최적해: 끝까지 수를 읽어 완벽하게 두는 상대(minimax) · 시드 3개 · 1,000판(선공/후공 반반)")


def fig2():
    pairs = [("35", "minimax_eval_exp2_35.md", "exp1_M", "exp2_35_used"),
             ("43", "minimax_eval_exp2_43.md", "exp2_43_agg", "exp2_43_used"),
             ("69", "minimax_eval_exp2_69.md", "exp2_69_agg", "exp2_69_used"),
             ("80", "minimax_eval_exp2_80.md", "exp2_80_agg", "exp2_80_used"),
             ("33 (p 52%)", "minimax_eval_structure.md", "str_p52_agg", "str_p52_used"),
             ("33 (p 68%)", "minimax_eval_structure.md", "str_p68_agg", "str_p68_used"),
             ("36 (p 84%)", "minimax_eval_structure.md", "str_p84_agg", "str_p84_used")]
    fig, ax = plt.subplots(figsize=(11, 5.4))
    style_axes(ax, ylim=(60, 108), yticks=[60, 70, 80, 90, 100])
    w = 0.38
    for k, (lab, f, a, u) in enumerate(pairs):
        r = rows(f)
        for dx, key, col, name in ((-w / 2, a, AGG, "집계 관측 (글자별 남은 단어 수만)"), (w / 2, u, USED, "단어별 사용 여부 포함 (어떤 단어를 썼는지까지)")):
            m, s = ms(r[key][7])
            bars(ax, [k + dx], [m], [s], col, w * 0.92, label=name if k == 0 else None, fs=10)
    ax.axvline(3.5, color=GRID, lw=1.5, ls="--")
    ax.text(1.5, 106, "실험 ② 어휘", ha="center", fontsize=11, color=TEXT_SOFT)
    ax.text(5, 106, "구조 확인 어휘 (p: 선공 필승 비율)", ha="center", fontsize=11, color=TEXT_SOFT)
    ax.set_xticks(range(len(pairs)), [p[0] + "단어" if "(" not in p[0] else p[0].replace(" (", "단어\n(") for p in pairs],
                  color=TEXT, fontsize=11, fontweight="bold")
    ax.set_ylabel("승리 수 선택 비율", color=TEXT_SOFT, fontsize=12)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.17), labelcolor=TEXT, fontsize=12)
    finish(fig, "fig2_exp2_hit.png", "관측 설계별 승리 수 선택 비율",
           "이기는 수가 있는 상태에서 이기는 수를 고른 비율 · 300,000스텝 · 시드 3개 · 세로축은 60%부터")


def fig3():
    r35, r69 = rows("minimax_eval_35_1m.md"), rows("minimax_eval_69_1m.md")
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    panels = (("35단어", [("집계 관측", AGG, r35["exp1_M"], r35["exp1_M_1m"]), ("사용 여부 포함", USED, r35["exp2_35_used"], r35["exp2_35_used_1m"])]),
              ("69단어", [("집계 관측", AGG, r69["exp2_69_agg"], r69["exp2_69_agg_1m"]), ("사용 여부 포함 (30만 스텝만)", USED, r69["exp2_69_used"], None)]))
    for ax, (title, series) in zip(axes, panels):
        style_axes(ax, ylim=(0, 58), yticks=[0, 10, 20, 30, 40, 50])
        w = 0.36
        for j, (label, col, a, b) in enumerate(series):
            for k, cell in enumerate((a, b)):
                if cell is None:
                    continue
                m, s = ms(cell[4])
                bars(ax, [k + (j - 0.5) * w], [m], [s], col, w * 0.92, label=label if k == 0 else None, fs=10.5)
        ax.axhline(50, ls="--", color=TEXT_SOFT, lw=1)
        ax.set_xlim(-0.55, 1.55)
        ax.set_xticks([0, 1], ["300,000 스텝", "1,000,000 스텝"], color=TEXT, fontsize=11.5, fontweight="bold")
        ax.set_title(title, fontsize=13, fontweight="bold", color=TEXT, loc="left")
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, labelcolor=TEXT, fontsize=11)
    axes[0].set_ylabel("최적해 상대 승률", color=TEXT_SOFT, fontsize=12)
    finish(fig, "fig3_long_training.png", "학습을 늘리면 상한에 가까워지는가",
           "사용 여부 포함 관측은 오르고 집계 관측은 그대로 · 점선: 이론 상한 약 50% · 시드 3개 · 35단어 1,000판, 69단어 300판")


def fig4():
    r = rows("side_gap.md")
    pts = [(float(c[4]), float(c[6]), "사용" in c[2]) for k, c in r.items() if len(c) == 8 and k != "설정"]
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    style_axes(ax, pct=False)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    lim = 52
    ax.fill_between([-5, lim], [-5, -5], [-5, lim], color="#f6f5f1", zorder=0)
    ax.plot([-5, lim], [-5, lim], ls="--", color=TEXT_SOFT, lw=1)
    below = sum(g1 > g2 for g1, g2, _ in pts)
    ax.text(lim - 1, 2, f"선공 격차가 더 큼\n{below}개 / {len(pts)}개", ha="right", fontsize=11.5, fontweight="bold", color=TEXT)
    ax.text(3, lim - 6, "후공 격차가 더 큼\n" + f"{len(pts) - below}개", ha="left", fontsize=11.5, color=TEXT_SOFT)
    for used, col, name in ((False, AGG, "집계 관측 (글자별 남은 단어 수만)"), (True, USED, "단어별 사용 여부 포함 (어떤 단어를 썼는지까지)")):
        xs = [g1 for g1, g2, u in pts if u == used]; ys = [g2 for g1, g2, u in pts if u == used]
        ax.scatter(xs, ys, s=70, color=col[0], edgecolor=col[1], linewidth=1.4, label=name, zorder=3)
    ax.set_xlim(-5, lim); ax.set_ylim(-5, lim)
    ax.set_xlabel("선공 격차 (상한 - 승률, %p)", color=TEXT_SOFT, fontsize=12)
    ax.set_ylabel("후공 격차 (%p)", color=TEXT_SOFT, fontsize=12)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, labelcolor=TEXT, fontsize=11.5)
    finish(fig, "fig4_side_gap.png", "선공과 후공 중 어디서 더 지는가",
           "최적해 평가 21개 설정 · 격차 = 이론 상한(선공 p, 후공 1-p) - 학습 정책의 승률")


def fig5():
    bias = rows("reward_compare_exp4_l20.md", last=True)   # 두 번째 표(탐욕 쪽 쏠림)
    lams = [("s00", "λ = 0"), ("s05", "λ = 0.05"), ("s20", "λ = 0.2")]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2))
    specs = ((axes[0], "탐욕 함정 선택률 (낮을수록 좋음)", lambda v, s: ms(bias[f"exp4_{v}_{s}"][3]), (0, 62), [0, 10, 20, 30, 40, 50]),
             (axes[1], "최적해 상대 승률 (높을수록 좋음)", lambda v, s: ms(rows(f"minimax_eval_exp4_{v}_l20.md")[f"exp4_{v}_{s}"][4]), (0, 62), [0, 10, 20, 30, 40, 50]))
    w = 0.26
    for ax, title, get, ylim, yt in specs:
        style_axes(ax, ylim=ylim, yticks=yt)
        for j, (s, lab) in enumerate(lams):
            vals = [get(v, s) for v in ("35", "69")]
            bars(ax, [k + (j - 1) * w for k in range(2)], [m for m, _ in vals], [e for _, e in vals], LAM[s], w * 0.92,
                 label=lab, fs=10)
        ax.set_xticks([0, 1], ["35단어", "69단어"], color=TEXT, fontsize=12, fontweight="bold")
        ax.set_title(title, fontsize=13, fontweight="bold", color=TEXT, loc="left")
    finish(fig, "fig5_reward_lambda.png", "중간 보상을 크게 하면(λ = 0.2) 탐욕 쪽 편향이 생긴다",
           "실험 ④ · 탐욕 함정: 탐욕 수는 모두 지는데 이기는 수가 따로 있는 상태 · 35단어 λ = 0.2는 시드 간 편차가 큼 · 승률은 거의 그대로",
           legend_ax=axes[0], ncol=3)


def curve_fig(names, labels, colors, fname, title, subtitle):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), sharey=True)
    opp_name = {"random": "vs Random", "greedy": "vs Greedy-Min", "killer": "vs Killer-First"}
    for ax, opp in zip(axes, ("random", "greedy", "killer")):
        style_axes(ax, ylim=(0, 104), yticks=[0, 25, 50, 75, 100])
        for n, lab, col in zip(names, labels, colors):
            steps, c, _ = curves(n)
            m, s = c[opp]
            ax.fill_between(steps / 1000, m - s, m + s, color=col[0], alpha=0.35, linewidth=0)
            ax.plot(steps / 1000, m, color=col[1], lw=2, label=lab)
        ax.set_title(opp_name[opp], fontsize=13, fontweight="bold", color=TEXT, loc="left")
        ax.set_xlabel("학습 스텝 (천)", color=TEXT_SOFT, fontsize=11)
    axes[0].set_ylabel("승률", color=TEXT_SOFT, fontsize=12)
    finish(fig, fname, title, subtitle, legend_ax=axes[0], ncol=len(names))


def fig7_9():
    curve_fig(["exp1_R", "exp1_P", "exp1_B", "exp1_M"], ["R 무작위만", "P 자기 정책만", "B 규칙 기반만", "M 자기 정책 + 규칙 기반"],
              [EXP1[n] for n in ("exp1_R", "exp1_P", "exp1_B", "exp1_M")], "fig7_curves_exp1.png",
              "실험 ① 학습 곡선", "35단어 · 50,000스텝마다 상대당 200판 · 선: 시드 3개 평균, 띠: 표준편차")
    for v in ("35", "69"):
        curve_fig([f"exp4_{v}_{s}" for s in ("s00", "s05", "s20")], ["λ = 0", "λ = 0.05", "λ = 0.2"], [LAM[s] for s in ("s00", "s05", "s20")],
                  f"fig{8 if v == '35' else 9}_curves_exp4_{v}.png", f"실험 ④ 학습 곡선 ({v}단어)",
                  "중간 보상 크기별 · 10,000스텝마다 상대당 200판 · 선: 시드 3개 평균, 띠: 표준편차")


def small_panels(axes, panels, labels, colors):
    """패널마다 막대 몇 개(단위가 서로 다른 지표를 나란히)."""
    for ax, (title, vals, unit, top) in zip(axes, panels):
        style_axes(ax, ylim=(0, top), pct=(unit == "%"))
        for i, (v, c) in enumerate(zip(vals, colors)):
            m, s = v if isinstance(v, tuple) else (v, 0)
            bars(ax, [i], [m], [s], c, 0.62, fmt="{:,.1f}" if unit != "개" else "{:,.0f}", fs=11)
        ax.set_xticks(range(len(labels)), labels, color=TEXT, fontsize=11, fontweight="bold")
        ax.set_title(title, fontsize=12.5, fontweight="bold", color=TEXT, loc="left")


def fig10():
    sel = rows("exp3_analysis.md", last=True)   # 선택 분석 표
    kill = {}   # 어휘 구조 표는 첫 칸이 둘 다 words_v2.txt라 rows()로 구분이 안 된다
    for line in open(os.path.join(RES, "exp3_analysis.md"), encoding="utf-8"):
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if c[0] == "words_v2.txt":
            kill[c[1]] = float(c[4].rstrip("%"))
    # Greedy-Min끼리 둔 결과는 results/*.md에 없어 수행명세서 8.3절 표의 값을 쓴다
    panels = [("한방 단어 비율", [kill["끔"], kill["켬"]], "%", 13),
              ("선공 승률 (Greedy-Min끼리)", [85.8, 56.8], "%", 108),
              ("평균 게임 길이 (턴, Greedy-Min끼리)", [2.6, 7.8], "턴", 9.5),
              ("학습 정책의 탐욕 일치율", [ms(sel[f"exp3_v2_{k}"][2]) for k in ("off", "on")], "%", 108)]
    fig, axes = plt.subplots(1, 4, figsize=(13, 4.8))
    small_panels(axes, panels, ["끔", "켬"], [PALETTE["gray"], PALETTE["green"]])
    finish(fig, "fig10_exp3_dueum.png", "두음법칙을 켜면 게임이 길고 균형 잡힌다",
           "실험 ③ · 5,015단어 · 막대: 두음법칙 끔 / 켬 · 학습 정책은 200,000스텝, 시드 3개 · 탐욕 일치율: Greedy-Min과 같은 수를 고른 비율")


def fig11():
    r = rows("cmp_analysis.md")
    names = ["exp3_v2_on", "cmp_v2_jamo", "cmp_v2_topm"]
    # 관측 크기는 env.base_dim, 학습 시간은 학습 로그의 시드별 범위 중앙값(수행명세서 2.4.1절)
    panels = [("관측 크기 (입력 숫자 개수)", [1330, 117, 132], "개", 1550),
              ("학습 시간 (분, 시드당)", [48.5, 39.5, 40], "분", 58),
              ("vs Greedy-Min 승률", [ms(r[n][4]) for n in names], "%", 108)]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.8))
    small_panels(axes, panels, ["전체 글자", "A 초성·종성\n빈도 요약", "B 상위 64글자\n+ 기타"],
                 [PALETTE["gray"], PALETTE["blue"], PALETTE["orange"]])
    finish(fig, "fig11_obs_compression.png", "AI 입력(관측)을 10분의 1로 줄여도 성능은 같다",
           "5,015단어 · 두음법칙 켬 · 200,000스텝 · 시드 3개 · 상대당 500판")


if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4, fig5, fig7_9, fig10, fig11):
        f()
