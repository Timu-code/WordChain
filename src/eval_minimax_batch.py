"""여러 학습 결과를 minimax로 한 번에 평가하고 설정별 표를 만든다.

사용: python src/eval_minimax_batch.py exp1_R exp1_B exp1_P exp1_M [--games 1000] [--pos-games 2000]
                                       [--out results/minimax_eval.md] [--node-limit 20000000] [--force]

- runs/<이름>/seed*/final.zip 을 모두 찾아 순서대로 평가한다(메모리 때문에 한 번에 하나씩).
- 모델마다 결과를 runs/<이름>/seed<n>/minimax_eval.json 에 저장한다. 이미 있으면 건너뛴다(--force로 다시 계산).
  중간에 멈춰도 같은 명령으로 이어서 할 수 있다.
- 비용 주의: 어휘가 43단어 이상이면 상태가 거의 재사용되지 않아 minimax 비용이 크게 늘어난다(43단어 모델 하나가 게임당 약 0.4M 노드).
  게임마다 minimax 메모를 비우므로 메모리는 일정하지만 시간이 든다. 큰 어휘는 --games 300 --pos-games 100 정도로 줄여 쓴다.
- 이론 상한: results/solvable_vocab.json 에 있는 어휘는 선공 필승 비율 p로 계산(완벽한 정책의 기대 승률: 선공 p, 후공 1−p).
"""
import argparse
import gc
import glob
import json
import os
import re
import time

import numpy as np

from env import ROOT
from eval_minimax import evaluate_run
from minimax import SolveLimit


def seed_dirs(name):
    paths = glob.glob(os.path.join(ROOT, "runs", name, "seed*", "final.zip"))
    return sorted(((int(re.search(r"seed(\d+)", p).group(1)), os.path.dirname(p)) for p in paths))


def theory():
    """어휘 파일 이름 -> 선공 필승 비율 p. solvable_vocab.json과 structure_vocab_scan.json(선택된 어휘)에서 읽는다."""
    out = {}
    for fn, rows in (("solvable_vocab.json", lambda d: d), ("structure_vocab_scan.json", lambda d: [dict(name=r["file"], p_first=r["p"]) for r in d["chosen"]])):
        p = os.path.join(ROOT, "results", fn)
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                out.update({r["name"]: r["p_first"] for r in rows(json.load(f))})
    return out


def pct(vals):
    return f"{100 * np.mean(vals):.1f} ± {100 * np.std(vals):.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--games", type=int, default=1000)
    ap.add_argument("--pos-games", type=int, default=300)
    ap.add_argument("--node-limit", type=int, default=20_000_000, help="게임(또는 상태) 하나당 minimax 노드 한도(메모리와 비례)")
    ap.add_argument("--out", default=os.path.join("results", "minimax_eval.md"))
    ap.add_argument("--share-memo", action="store_true", help="게임 사이에 minimax 메모를 공유(35단어 이하에서 빠름, --node-limit은 전체 한도로 80000000 권장)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    results = []
    for name in args.names:
        found = seed_dirs(name)
        if not found:
            print(f"[{name}] final.zip 없음 - 건너뜀", flush=True)
        for seed, d in found:
            cache = os.path.join(d, "minimax_eval.json")
            if os.path.exists(cache) and not args.force:
                with open(cache, encoding="utf-8") as f:
                    results.append(json.load(f))
                print(f"[{name} seed{seed}] 저장된 결과 사용", flush=True)
                continue
            t0 = time.time()
            print(f"[{name} seed{seed}] 평가 시작", flush=True)
            try:
                r = evaluate_run(name, seed, games=args.games, pos_games=args.pos_games,
                                node_limit=args.node_limit, share_memo=args.share_memo)
            except SolveLimit:
                print(f"[{name} seed{seed}] minimax 노드 한도 초과 - 제외", flush=True)
                continue
            with open(cache, "w", encoding="utf-8") as f:
                json.dump(r, f, ensure_ascii=False, indent=2)
            results.append(r)
            print(f"[{name} seed{seed}] 완료 승률 {r['win_rate']:.3f} (선 {r['first']:.3f}/후 {r['second']:.3f}) "
                  f"승리수선택 {r['hit']:.3f} ({time.time() - t0:.0f}초)", flush=True)
            gc.collect()   # minimax 메모를 다음 평가 전에 해제

    if not results:
        print("평가할 결과가 없습니다.")
        return
    p_first = theory()
    lines = ["# minimax 상대 평가", "",
             f"모델당 {args.games}판(선공/후공 반반) + 무작위 진행 {args.pos_games}판의 상태에서 승리 수 선택 비율. "
             "이론 상한은 완벽한 정책의 기대 승률(선공 p, 후공 1−p)이다.", "",
             "| 설정 | 어휘(단어 수) | 관측 | 시드 수 | minimax 상대 승률 | 선공 | 후공 | 승리 수 선택 | 이론 상한 선공/후공 |",
             "|---|---|---|---|---|---|---|---|---|"]
    names = list(dict.fromkeys(r["name"] for r in results))
    for n in names:
        rs = [r for r in results if r["name"] == n]
        p = p_first.get(rs[0]["words"])
        bound = f"{100 * p:.1f} / {100 * (1 - p):.1f}" if p is not None else "-"
        lines.append(f"| {n} | {rs[0]['words']} ({rs[0]['n_words']}) | {'단어별 사용 여부 포함' if rs[0]['used_obs'] else '집계'} | "
                     f"{len(rs)} | {pct([r['win_rate'] for r in rs])} | {pct([r['first'] for r in rs])} | "
                     f"{pct([r['second'] for r in rs])} | {pct([r['hit'] for r in rs])} | {bound} |")
    lines += ["", "## 모델별 결과", "",
              "| 설정 | 시드 | 승률 | 선공 | 후공 | 승리 수 선택 | 상태 수 |", "|---|---|---|---|---|---|---|"]
    for r in results:
        lines.append(f"| {r['name']} | {r['seed']} | {100 * r['win_rate']:.1f} | {100 * r['first']:.1f} | "
                     f"{100 * r['second']:.1f} | {100 * r['hit']:.1f} | {r['n_pos']} |")
    out = args.out if os.path.isabs(args.out) else os.path.join(ROOT, args.out)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("저장:", out)


if __name__ == "__main__":
    main()
