"""한방 단어 사용률을 '고정 한방'과 '상황 한방'으로 나눠 재서, 일상어 목록에서 사용률이 낮은 원인을 찾는다.

- 고정 한방: 게임 시작 때부터 끝 글자로 시작하는(두음법칙 포함) 다른 단어가 없는 단어. 단어 자체의 성질이다.
- 상황 한방: 시작 때는 이을 단어가 있었지만 게임 중 그 단어들이 다 쓰여 지금은 상대가 이을 수 없는 단어.
상태 분류: 고정 한방이 하나라도 있으면 '고정', 상황 한방만 있으면 '상황'.
측정은 analyze_v2와 같이 무작위로 진행한 게임의 모든 상태에서 한다(시드 1, 300게임).

사용: python src/analyze_kill.py exp3_v2_on ext_daily_on ext_daily_400k [--pos-games 300] [--out results/kill_analysis.md]
"""
import argparse
import glob
import json
import os
import re

import numpy as np
from sb3_contrib import MaskablePPO

from env import ROOT, WordChainCore, load_words
from selfplay import ModelPolicy


def kill_metrics(me, words, used_obs=False, dueum=False, pos_games=300, seed=1, obs_mode="full"):
    core = WordChainCore(words, dueum=dueum, used_obs=used_obs, obs_mode=obs_mode)
    static = (core.eff0[core.last] - core.self_follow) == 0          # 단어별 고정 한방 여부
    rng = np.random.default_rng(seed)
    cnt = {k: [0, 0] for k in ("static", "dynamic")}                 # [한방을 둔 상태 수, 상태 수]
    missed_opp = []                                                   # 한방을 놓친 상태에서 고른 수 뒤 상대 선택지
    n_states = 0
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
            n_states += 1
            kills = cand[opp == 0]
            if len(kills):
                kind = "static" if static[kills].any() else "dynamic"
                a = me.act(core)
                hit = int(core.opp_options_after([a])[0]) == 0
                cnt[kind][0] += hit
                cnt[kind][1] += 1
                if not hit:
                    missed_opp.append(int(core.opp_options_after([a])[0]))
            core.play_word(int(rng.choice(cand)))
            mover = 1 - mover
    r = lambda h, n: h / n if n else float("nan")
    return dict(n_states=n_states, static_n=cnt["static"][1], static_rate=r(*cnt["static"]),
                dynamic_n=cnt["dynamic"][1], dynamic_rate=r(*cnt["dynamic"]),
                total_rate=r(cnt["static"][0] + cnt["dynamic"][0], cnt["static"][1] + cnt["dynamic"][1]),
                missed_opp_median=float(np.median(missed_opp)) if missed_opp else float("nan"),
                static_word_ratio=float(static.mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--pos-games", type=int, default=300)
    ap.add_argument("--out", default=os.path.join("results", "kill_analysis.md"))
    args = ap.parse_args()
    L = ["# 한방 단어 사용률 분석 (고정 한방 대 상황 한방)", "",
         f"무작위로 진행한 {args.pos_games}게임의 모든 상태 중 한방 단어가 있는 상태에서, 모델이 한방 단어를 둔 비율(시드 평균 ± 표준편차).", "",
         "| 설정 | 시드 수 | 고정 한방 단어 비율 | 고정 한방 상태 수 | 고정 한방 사용률 | 상황 한방 상태 수 | 상황 한방 사용률 | 전체 사용률 | 놓쳤을 때 상대 선택지(중앙값) |",
         "|---|---|---|---|---|---|---|---|---|"]
    ms = lambda v: f"{100 * np.nanmean(v):.1f} ± {100 * np.nanstd(v):.1f}"
    for name in args.names:
        rows = []
        for p in sorted(glob.glob(os.path.join(ROOT, "runs", name, "seed*", "final.zip"))):
            d = os.path.dirname(p)
            cache = os.path.join(d, "kill_metrics.json")
            if os.path.exists(cache):
                rows.append(json.load(open(cache, encoding="utf-8")))
                continue
            cfg = json.load(open(os.path.join(d, "config.json"), encoding="utf-8"))
            me = ModelPolicy(MaskablePPO.load(os.path.join(d, "final"), device="cpu").policy, deterministic=True)
            res = kill_metrics(me, load_words(cfg["words"]), cfg.get("used_obs", False), cfg.get("dueum", False), args.pos_games, obs_mode=cfg.get("obs_mode", "full"))
            json.dump(res, open(cache, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
            rows.append(res)
            print(f"[{name} {re.search(r'seed(\d+)', d).group(0)}] 완료", flush=True)
        L.append(f"| {name} | {len(rows)} | {100 * rows[0]['static_word_ratio']:.1f}% | {int(np.mean([r['static_n'] for r in rows]))} | "
                 f"{ms([r['static_rate'] for r in rows])} | {int(np.mean([r['dynamic_n'] for r in rows]))} | {ms([r['dynamic_rate'] for r in rows])} | "
                 f"{ms([r['total_rate'] for r in rows])} | {np.nanmean([r['missed_opp_median'] for r in rows]):.1f} |")
    out = args.out if os.path.isabs(args.out) else os.path.join(ROOT, args.out)
    open(out, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
