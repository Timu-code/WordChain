"""설정별 마지막 평가의 평균과 표준편차를 마크다운 표로 저장한다."""

import argparse
import glob
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="시드별 평가 결과 요약 표 생성")
    parser.add_argument("names", nargs="+", help="설정 이름")
    parser.add_argument("--tag", help="코드 버전 태그")
    args = parser.parse_args()

    output = []
    if args.tag:
        output.extend([f"코드 버전: {args.tag}", ""])
    overall_rows = []
    turn_rows = []

    for name in args.names:
        paths = sorted(glob.glob(str(Path("runs") / name / "seed*" / "eval.jsonl")))
        if not paths:
            output.append(f"{name}: 데이터 없음")
            continue
        results = []
        for path in paths:
            with open(path, encoding="utf-8") as f:
                lines = [line for line in f if line.strip()]
            if not lines:
                output.append(f"{name} / {Path(path).parent.name}: 데이터 없음")
                continue
            results.append(json.loads(lines[-1]))

        if not results:
            continue

        overall = [name, str(len(results))]
        turns = [name]
        for opponent in ("random", "greedy", "killer"):
            values = np.array([result[opponent] for result in results]) * 100
            first = np.mean([result[f"{opponent}_first"] for result in results]) * 100
            second = np.mean([result[f"{opponent}_second"] for result in results]) * 100
            overall.append(f"{np.mean(values):.1f} ± {np.std(values):.1f}")
            turns.append(f"{first:.1f} / {second:.1f}")
        overall_rows.append("| " + " | ".join(overall) + " |")
        turn_rows.append("| " + " | ".join(turns) + " |")

    if overall_rows:
        if output and output[-1]:
            output.append("")
        output.extend([
            "| 설정 | 시드 수 | vs Random | vs Greedy-Min | vs Killer-First |",
            "|---|---|---|---|---|",
            *overall_rows,
            "",
            "| 설정 | Random 선공/후공 | Greedy-Min 선공/후공 | Killer-First 선공/후공 |",
            "|---|---|---|---|",
            *turn_rows,
        ])

    markdown = "\n".join(output) + "\n"
    print(markdown, end="")
    destination = Path("results") / "summary.md"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(markdown, encoding="utf-8")


if __name__ == "__main__":
    main()
