"""큰 어휘(minimax를 못 쓰는 5,015단어 등)의 학습 결과를 minimax 없이 분석한다. 실험 ③(두음법칙 켬/끔)용.

사용: python src/analyze_v2.py exp3_v2_off exp3_v2_on [--games 500] [--pos-games 300] [--out results/exp3_analysis.md]

- 어휘 구조: 한방 단어 비율, 평균 상대 선택지 수(두음법칙 규칙에 따라 달라짐)
- 기준선 대전: Random / Greedy-Min / Killer-First 상대 승률(선공/후공 분리), 학습 중 평가(200판)보다 판수가 많다.
- 선택 분석(무작위로 진행한 게임의 모든 상태에서):
  · 한방 사용률: 한방 단어를 둘 수 있을 때 실제로 둔 비율(최적 정책은 항상 둠)
  · 탐욕 일치율: Greedy-Min이 고르는 수(상대 선택지 최소)와 같은 수를 고른 비율
  · 상대 선택지 수: 모델이 고른 수 뒤에 상대에게 남는 단어 수의 평균, 같은 상태에서 가능한 최솟값·평균과 비교
- 시드별 결과는 runs/<이름>/seed<n>/analysis_v2.json 에 저장해 이어서 실행할 수 있다.
"""
import argparse
import glob
import json
import os
import re

import numpy as np
from sb3_contrib import MaskablePPO

from baselines import GreedyMin, KillerFirst, RandomPolicy
from env import ROOT, WordChainCore, load_words
from evaluate import play
from selfplay import ModelPolicy


def vocab_structure(words, dueum):
    core = WordChainCore(words, dueum=dueum)
    opp = core.eff[core.last] - core.self_follow
    return dict(n=len(words), dead=int((opp == 0).sum()), dead_ratio=float((opp == 0).mean()),
                mean_opp=float(opp.mean()), median_opp=float(np.median(opp)))


def position_metrics(me, words, used_obs=False, dueum=False, pos_games=300, seed=1, obs_mode="full"):
    core = WordChainCore(words, dueum=dueum, used_obs=used_obs, obs_mode=obs_mode)
    rng = np.random.default_rng(seed)
    n = n_kill = hit_kill = agree = 0
    chosen, best, mean = [], [], []
    for _ in range(pos_games):
        core.reset_state()
        while True:
            w = int(rng.integers(core.n))
            if core.eff[core.last[w]] - core.self_follow[w] >= 1:
                break
        core.play_word(w)
        mover = 0
        while core.n_options() > 0:
            core.mover = mover
            cand = core.candidates()
            opp = core.opp_options_after(cand)
            a = me.act(core)
            oa = int(opp[int(np.flatnonzero(cand == a)[0])])
            n += 1
            agree += oa == opp.min()
            if (opp == 0).any():
                n_kill += 1
                hit_kill += oa == 0
            chosen.append(oa)
            best.append(int(opp.min()))
            mean.append(float(opp.mean()))
            core.play_word(int(rng.choice(cand)))
            mover = 1 - mover
    r = lambda a, b: a / b if b else float("nan")
    return dict(n_pos=n, greedy_agree=r(agree, n), n_kill=n_kill, kill_rate=r(hit_kill, n_kill),
                opp_chosen=float(np.mean(chosen)), opp_min=float(np.mean(best)), opp_mean=float(np.mean(mean)))


def analyze_run(d, games, pos_games):
    cache = os.path.join(d, "analysis_v2.json")
    if os.path.exists(cache):
        return json.load(open(cache, encoding="utf-8"))
    cfg = json.load(open(os.path.join(d, "config.json"), encoding="utf-8"))
    words = load_words(cfg["words"])
    dueum, used, mode = cfg.get("dueum", False), cfg.get("used_obs", False), cfg.get("obs_mode", "full")
    me = ModelPolicy(MaskablePPO.load(os.path.join(d, "final"), device="cpu").policy, deterministic=True)
    core = WordChainCore(words, dueum=dueum, used_obs=used, obs_mode=mode)
    res = {}
    for nm, pol in (("random", RandomPolicy(21)), ("greedy", GreedyMin(22)), ("killer", KillerFirst(23))):
        r = play(me, pol, words, n_games=games, seed=7, core=core)
        res[nm] = dict(win=r["win_rate"], first=r["first_win_rate"], second=r["second_win_rate"], avg_len=r["avg_len"])
    res["pos"] = position_metrics(me, words, used, dueum, pos_games, obs_mode=mode)
    res["cfg"] = dict(words=cfg["words"], dueum=dueum, used_obs=used, steps=cfg["total_steps"])
    json.dump(res, open(cache, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    return res


def ms(v, pct=True):
    v = np.array([x for x in v if x == x], dtype=float)
    if not len(v):
        return "-"
    return f"{100 * v.mean():.1f} ± {100 * v.std():.1f}" if pct else f"{v.mean():.1f} ± {v.std():.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--games", type=int, default=500)
    ap.add_argument("--pos-games", type=int, default=300)
    ap.add_argument("--out", default=os.path.join("results", "exp3_analysis.md"))
    args = ap.parse_args()

    runs = {}
    for name in args.names:
        paths = glob.glob(os.path.join(ROOT, "runs", name, "seed*", "final.zip"))
        runs[name] = sorted((int(re.search(r"seed(\d+)", p).group(1)), os.path.dirname(p)) for p in paths)
    res = {}
    for name, ds in runs.items():
        res[name] = []
        for seed, d in ds:
            print(f"[{name} seed{seed}] 분석 중", flush=True)
            res[name].append(analyze_run(d, args.games, args.pos_games))

    L = ["# 큰 어휘 학습 결과 분석 (minimax 없음)", ""]
    cfgs = {n: r[0]["cfg"] for n, r in res.items() if r}
    words = {c["words"] for c in cfgs.values()}
    L += ["## 어휘 구조 (두음법칙 규칙에 따른 차이)", "",
          "| 어휘 | 두음법칙 | 단어 수 | 한방 단어 | 한방 비율 | 평균 상대 선택지 | 중앙값 |", "|---|---|---|---|---|---|---|"]
    for w in sorted(words):
        ws = load_words(w)
        for du in (False, True):
            s = vocab_structure(ws, du)
            L.append(f"| {w} | {'켬' if du else '끔'} | {s['n']} | {s['dead']} | {s['dead_ratio']:.1%} | {s['mean_opp']:.1f} | {s['median_opp']:.0f} |")
    L += ["", f"## 기준선 대전 (시드 평균 ± 표준편차, 상대당 {args.games}판, 선공/후공 반반)", "",
          "| 설정 | 두음법칙 | 시드 수 | vs Random | vs Greedy-Min | vs Killer-First | Greedy-Min 상대 선공/후공 |", "|---|---|---|---|---|---|---|"]
    for n, rs in res.items():
        if not rs:
            continue
        g1 = np.mean([r["greedy"]["first"] for r in rs]); g2 = np.mean([r["greedy"]["second"] for r in rs])
        L.append(f"| {n} | {'켬' if cfgs[n]['dueum'] else '끔'} | {len(rs)} | {ms([r['random']['win'] for r in rs])} | "
                 f"{ms([r['greedy']['win'] for r in rs])} | {ms([r['killer']['win'] for r in rs])} | {100 * g1:.0f} / {100 * g2:.0f} |")
    L += ["", f"## 선택 분석 (무작위로 진행한 {args.pos_games}게임의 모든 상태)", "",
          "| 설정 | 한방 사용률 | 탐욕 일치율 | 모델이 고른 수 뒤 상대 선택지 | 같은 상태의 최솟값 | 같은 상태의 평균 |", "|---|---|---|---|---|---|"]
    for n, rs in res.items():
        if not rs:
            continue
        p = [r["pos"] for r in rs]
        L.append(f"| {n} | {ms([x['kill_rate'] for x in p])} | {ms([x['greedy_agree'] for x in p])} | "
                 f"{ms([x['opp_chosen'] for x in p], False)} | {ms([x['opp_min'] for x in p], False)} | {ms([x['opp_mean'] for x in p], False)} |")
    out = args.out if os.path.isabs(args.out) else os.path.join(ROOT, args.out)
    open(out, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    print("\n".join(L))
    print("저장:", out)


if __name__ == "__main__":
    main()
