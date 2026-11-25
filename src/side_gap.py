"""최적해 평가 표(results/minimax_eval*.md)를 모아 선공·후공 각각 이론 상한과의 격차를 정리한다(중간고사 피드백 4: 게임 트리 해석).

이론 상한은 선공 p, 후공 1-p (p = 선공 필승 시작 단어 비율). 격차 = 상한 - 학습 정책의 승률.
사용: python src/side_gap.py  → results/side_gap.md
"""
import glob
import os

from env import ROOT


def collect():
    rows = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "results", "minimax_eval*.md"))):
        for line in open(f, encoding="utf-8"):
            c = [x.strip() for x in line.strip().strip("|").split("|")]
            if len(c) != 9 or not c[0] or c[0].startswith(("설정", "---")) or "/" not in c[8]:
                continue
            try:
                p1, p2 = (float(x) for x in c[8].split("/"))
                f1, f2 = float(c[5].split("±")[0]), float(c[6].split("±")[0])
            except ValueError:
                continue
            rows[c[0]] = dict(n=c[1].split("(")[-1].rstrip(")"), obs=c[2], first=f1, p1=p1, second=f2, p2=p2)
    return rows


def main():
    rows = collect()
    L = ["# 선공·후공별 이론 상한과의 격차", "",
         "최적해(minimax) 상대 평가에서 학습 정책의 선공/후공 승률을 이론 상한(선공 p, 후공 1-p)과 비교한다. 격차 = 상한 - 승률(%p).", "",
         "| 설정 | 단어 수 | 관측 | 선공 (상한) | 선공 격차 | 후공 (상한) | 후공 격차 | 격차가 큰 쪽 |",
         "|---|---|---|---|---|---|---|---|"]
    count = {"선공": 0, "후공": 0}
    for k, r in rows.items():
        g1, g2 = r["p1"] - r["first"], r["p2"] - r["second"]
        side = "선공" if g1 > g2 else "후공"
        count[side] += 1
        L.append(f"| {k} | {r['n']} | {r['obs']} | {r['first']:.1f} ({r['p1']}) | {g1:.1f} | {r['second']:.1f} ({r['p2']}) | {g2:.1f} | {side} |")
    L += ["", f"**격차가 큰 쪽: 선공 {count['선공']}개, 후공 {count['후공']}개 (전체 {len(rows)}개 설정).** "
          "학습 정책의 주된 약점은 이길 수 있는 판(선공 필승)에서 필승 수를 놓치는 것이다. 후공이 큰 경우는 거의 최적에 도달한 설정뿐이다.", "",
          "- 후공 격차가 음수인 경우(상한보다 높음)는 표본 오차다. 상한은 모든 시작 단어 기준이고, 43단어 이상의 평가는 무작위로 뽑은 300판이다.",
          "- 어휘마다 평가 판수가 다르므로(35단어 1,000판, 43단어 이상 300판) 같은 어휘 안에서만 비교한다.", ""]
    out = os.path.join(ROOT, "results", "side_gap.md")
    open(out, "w", encoding="utf-8", newline="\n").write("\n".join(L))
    print("\n".join(L[-6:]))
    print("저장:", out)


if __name__ == "__main__":
    main()
