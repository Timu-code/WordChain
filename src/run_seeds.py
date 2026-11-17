"""설정 하나로 여러 시드의 학습을 실행한다."""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime


def main():
    parser = argparse.ArgumentParser(description="여러 시드로 순차 학습")
    parser.add_argument("--config", required=True, help="JSON 설정 파일 경로")
    parser.add_argument("--seeds", type=int, nargs="+", required=True, help="실행할 시드")
    parser.add_argument("--set", dest="overrides", nargs="*", default=[], help="설정 덮어쓰기: 이름=값")
    args = parser.parse_args()

    print(f"config: {args.config}")
    print(f"seeds: {args.seeds}")
    print(f"set: {args.overrides}")

    with open(args.config, encoding="utf-8") as f:
        config = json.load(f)
    name = config["name"]
    print(f"name: {name}")

    succeeded = []
    failed = []
    skipped = []

    for seed in args.seeds:
        final_path = os.path.join("runs", name, f"seed{seed}", "final.zip")
        if os.path.exists(final_path):
            print(f"[시드 {seed}] 건너뜀")
            skipped.append(seed)
        else:
            command = [
                sys.executable, "src/train.py", "--config", args.config,
                "--set", f"seed={seed}", *args.overrides,
            ]
            print(f"[시드 {seed}] 시작 {datetime.now():%H:%M:%S}", flush=True)
            started = time.perf_counter()
            try:
                result = subprocess.run(command, check=False)
                success = result.returncode == 0
            except OSError as exc:
                print(f"[시드 {seed}] 실행 오류: {exc}", flush=True)
                success = False
            elapsed = time.perf_counter() - started
            if success:
                succeeded.append(seed)
                status = "완료"
            else:
                failed.append(seed)
                status = "실패"
            print(
                f"[시드 {seed}] {status} {datetime.now():%H:%M:%S} "
                f"(소요 {elapsed:.0f}초)",
                flush=True,
            )

    def format_seeds(seeds):
        return " ".join(map(str, seeds)) if seeds else "없음"

    print("---- 결과 ----")
    print(
        f"성공: {format_seeds(succeeded)} / 실패: {format_seeds(failed)} / "
        f"건너뜀: {format_seeds(skipped)}"
    )


if __name__ == "__main__":
    main()
