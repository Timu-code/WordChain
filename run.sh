#!/usr/bin/env bash
# WordChain 웹 대전 실행 (macOS·Linux). ./run.sh 하면 처음 한 번 설치하고, 웹을 띄운 뒤 브라우저를 연다.
set -e
cd "$(dirname "$0")"

if [ ! -x .venv/bin/python ]; then
  PY=$(command -v python3.12 || command -v python3.11 || command -v python3.10 || command -v python3 || true)
  if [ -z "$PY" ]; then
    echo "Python 3.10~3.12를 찾지 못했습니다. https://www.python.org 에서 3.12를 설치한 뒤 다시 실행하세요."
    exit 1
  fi
  echo "가상환경을 만듭니다..."
  if ! "$PY" -m venv .venv; then
    rm -rf .venv   # 반쯤 만들어진 폴더가 남으면 다음 실행이 설치 단계에서 엉뚱하게 실패한다
    echo
    echo "가상환경을 만들지 못했습니다. Ubuntu·Debian이면 먼저 설치한 뒤 다시 실행하세요:"
    echo "  sudo apt install python3-venv"
    exit 1
  fi
fi

# 설치한 requirements.txt를 복사해 둔다. 저장소를 업데이트해 내용이 바뀌면 다시 설치한다.
if ! cmp -s requirements.txt .venv/installed.txt; then
  echo "라이브러리를 설치합니다 (처음 한 번, 또는 requirements.txt가 바뀌었을 때. 2~5분)..."
  if [ "$(uname)" = "Linux" ]; then
    # 기본 torch는 GPU용이라 수 GB다. 웹 대전과 테스트는 CPU 버전으로 충분하다
    .venv/bin/python -m pip install -q torch --index-url https://download.pytorch.org/whl/cpu
  fi
  .venv/bin/python -m pip install -q -r requirements.txt
  cp requirements.txt .venv/installed.txt
fi

exec .venv/bin/python src/web_app.py --open
