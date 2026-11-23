"""보상 설계 비교(실험 ④): 수렴 속도와 '탐욕 쪽으로 쏠림'을 재서 설정별 표를 만든다.

사용: python src/reward_compare.py exp1_M exp4_35_s05 [--thr 0.7] [--bias] [--pos-games 100] [--out results/reward_compare.md]

- 수렴 속도: eval.jsonl(50k 스텝마다 기준선 상대 평가)에서 Greedy-Min 상대 승률이 처음 thr 이상이 된 스텝. 도달 못 하면 '미도달'.
- --bias: minimax로 아래 지표를 잰다(어휘는 설정의 words를 따름, 시드별 결과는 bias_metrics.json에 저장).
  · 탐욕 일치율: 모델의 수가 Greedy-Min이 고르는 수(상대 선택지 최소)와 같은 비율
  · 한방 사용률: 상대가 이을 수 없는 한방 단어를 둘 수 있을 때 실제로 둔 비율(최적 정책은 항상 둠)
  · 탐욕 함정 선택률: Greedy-Min의 수가 모두 지는 수인데 이기는 수가 따로 있는 상태에서, 모델이 탐욕 수를 고른 비율(정답 편향)
"""
import argparse
import glob
import json
import os
import re

import numpy as np
from sb3_contrib import MaskablePPO

from env import ROOT, WordChainCore, load_words
from eval_minimax import _PerGame
from minimax import Minimax
from selfplay import ModelPolicy


def bias_metrics(me, words, used_obs=False, dueum=False, pos_games=100, node_limit=20_000_000):
    core = WordChainCore(words, dueum=dueum, used_obs=used_obs)
    mm = Minimax(core, node_limit=node_limit, seed=0)
    pg = _PerGame(mm)
    rng = np.random.default_rng(1)
    n = agree = n_kill = hit_kill = n_trap = in_trap = 0
    for _ in range(pos_games):
        pg.reset()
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
            used = mm._used_mask()
            win = {int(x) for x in cand if not mm.wins(mm.last[int(x)], used | (1 << int(x)))}
            greedy = {int(x) for x in cand[opp == opp.min()]}
            kill = {int(x) for x in cand[opp == 0]}
            a = me.act(core)
            n += 1
            agree += a in greedy
            if kill:
                n_kill += 1
                hit_kill += a in kill
            if win and not (greedy & win):    # 탐욕 수는 모두 지는데 이기는 수는 따로 있는 상태
                n_trap += 1
                in_trap += a in greedy
            core.play_word(int(rng.choice(cand)))
            mover = 1 - mover
    pg.reset()
    r = lambda a, b: a / b if b else float("nan")
    return dict(n_pos=n, greedy_agree=r(agree, n), n_kill=n_kill, kill_rate=r(hit_kill, n_kill),
                n_trap=n_trap, trap_rate=r(in_trap, n_trap), nodes=pg.total)


def seed_dirs(name):
    paths = glob.glob(os.path.join(ROOT, "runs", name, "seed*", "final.zip"))
    return sorted((int(re.search(r"seed(\d+)", p).group(1)), os.path.dirname(p)) for p in paths)


def first_step(recs, thr):
    for r in recs:
        if r["greedy"] >= thr:
            return r["steps"]
    return None


def bias_for_run(d, pos_games, node_limit):
    cache = os.path.join(d, "bias_metrics.json")
    if os.path.exists(cache):
        return json.load(open(cache, encoding="utf-8"))
    cfg = json.load(open(os.path.join(d, "config.json"), encoding="utf-8"))
    me = ModelPolicy(MaskablePPO.load(os.path.join(d, "final"), device="cpu").policy, deterministic=True)
    res = bias_metrics(me, load_words(cfg["words"]), cfg.get("used_obs", False), cfg.get("dueum", False),
                       pos_games, node_limit)
    json.dump(res, open(cache, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    return res


def ms(vals, pct=True):
    v = np.array([x for x in vals if x == x], dtype=float)
    if not len(v):
        return "-"
    return f"{100 * v.mean():.1f} ± {100 * v.std():.1f}" if pct else f"{v.mean():.0f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--thr", type=float, default=0.7)
    ap.add_argument("--bias", action="store_true")
    ap.add_argument("--pos-games", type=int, default=100)
    ap.add_argument("--node-limit", type=int, default=20_000_000)
    ap.add_argument("--out", default=os.path.join("results", "reward_compare.md"))
    args = ap.parse_args()

    lines = [f"# 보상 설계 비교", "",
             f"수렴 속도 = Greedy-Min 상대 승률이 처음 {args.thr:.0%} 이상이 된 스텝(50k 간격 평가, 시드 평균).", "",
             "| 설정 | 시드 수 | 수렴 스텝(시드별) | 최종 vs Greedy-Min | 최종 vs Killer-First |",
             "|---|---|---|---|---|"]
    per = {}
    for name in args.names:
        found = seed_dirs(name)
        per[name] = found
        steps, g, k = [], [], []
        for seed, d in found:
            recs = [json.loads(l) for l in open(os.path.join(d, "eval.jsonl"), encoding="utf-8")]
            steps.append(first_step(recs, args.thr))
            g.append(recs[-1]["greedy"])
            k.append(recs[-1]["killer"])
        txt = ", ".join("미도달" if s is None else f"{s // 1000}k" for s in steps)
        lines.append(f"| {name} | {len(found)} | {txt} | {ms(g)} | {ms(k)} |")
    if args.bias:
        lines += ["", f"## 탐욕 쪽으로 쏠림 (minimax 기준, 모델당 무작위 {args.pos_games}게임)", "",
                  "| 설정 | 탐욕 일치율 | 한방 사용률 | 탐욕 함정 선택률 (함정 상태 수) |", "|---|---|---|---|"]
        for name, found in per.items():
            rs = [bias_for_run(d, args.pos_games, args.node_limit) for _, d in found]
            lines.append(f"| {name} | {ms([r['greedy_agree'] for r in rs])} | {ms([r['kill_rate'] for r in rs])} | "
                         f"{ms([r['trap_rate'] for r in rs])} ({sum(r['n_trap'] for r in rs)}) |")
    out = args.out if os.path.isabs(args.out) else os.path.join(ROOT, args.out)
    open(out, "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("저장:", out)


if __name__ == "__main__":
    main()
