# wordchain-rl

자기 대전 PPO(+ 불가능한 행동 마스킹)를 이용한 한국어 끝말잇기 AI.

## 개요

강화학습 에이전트가 끝말잇기를 하도록 학습시키고, 규칙 기반 전략과 최적 전략(minimax)에 비교한다.

| 항목 | 내용 |
|---|---|
| 게임 | 두 명이 번갈아 단어를 잇는다. 이미 쓴 단어와 한 글자 단어는 금지이며, 이을 단어가 없는 쪽이 진다. |
| 상태 | 이어야 할 글자 + 글자별로 아직 안 쓴 단어 수 |
| 행동 | 이어야 할 글자로 시작하는 미사용 단어 1개 (낼 수 없는 단어는 행동 마스킹으로 제외) |
| 보상 | 승리 +1 / 패배 −1 |
| 학습 | PPO + 행동 마스킹, 과거 정책과 기준선을 섞은 상대 풀로 자기 대전 |

**기준선**

| 이름 | 규칙 |
|---|---|
| Random | 낼 수 있는 단어 중 무작위 |
| Greedy-Min | 단어를 낸 뒤 상대에게 이을 단어가 가장 적게 남는 단어 |
| Killer-First | 상대가 이을 수 없는 단어(한방 단어)가 있으면 그것, 없으면 무작위 |
| Minimax | 모든 수순을 끝까지 탐색한 최적 전략 (수십~80단어 정도의 작은 어휘에서만 계산 가능) |

평가는 상대당 1,000판이며 선공/후공 승률을 나누어 본다.

## 설치

Python 3.10~3.12가 필요하다(3.12.7에서 개발). GPU는 필요 없다.

```
git clone https://github.com/Timu-code/WordChain.git
cd WordChain

py -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
```

설치 확인:
```
.venv\Scripts\python -m pytest tests -q
```

## 사용법

아래 `python`은 가상환경의 파이썬이다. 가상환경을 켜지 않았다면 `.venv\Scripts\python`으로 바꿔 실행한다(예: `.venv\Scripts\python src/web_app.py`). 켜려면 PowerShell에서 `.venv\Scripts\Activate.ps1`(실행 정책 오류가 나면 명령 프롬프트에서 `.venv\Scripts\activate`).

```
# 짧은 학습 (약 1분)
python src/train.py --config configs/ppo_v1_random.json --set total_steps=40000 eval_every=20000 seed=99

# 학습
python src/train.py --config configs/ppo_v1_random.json
python src/train.py --config configs/ppo_v1_selfplay.json

# 여러 시드로 학습 (설정 하나를 시드 0, 1, 2 순서로, 이미 끝난 시드는 건너뜀)
python src/run_seeds.py --config configs/exp1_M.json --seeds 0 1 2

# 시드별 결과 표: 학습 중 마지막 기준선 상대 평가(상대당 200판)의 평균 ± 표준편차, results/summary.md에도 저장
python src/summarize.py exp1_R exp1_B exp1_P exp1_M --tag exp1-start

# 기준선 대전표, minimax 점검 (수 분 소요)
python src/run_baselines.py

# 학습 결과를 minimax(최적 정책)와 대결시켜 평가 (모델마다 수 분 소요, 43단어 이상은 --games 300 --pos-games 100 권장)
python src/eval_minimax_batch.py exp1_R exp1_B exp1_P exp1_M

# 보상 설계 비교: 수렴 속도와 탐욕 쪽으로 쏠림(--bias는 minimax 사용)
python src/reward_compare.py exp4_35_s00 exp4_35_s05 --bias

# 모델끼리 직접 대전 (같은 어휘·두음법칙 설정, 관측 설계가 달라도 됨)
python src/head2head.py str_p52_agg str_p52_used

# 큰 어휘(5,015단어) 결과 분석: 어휘 구조, 기준선 대전, 선택 양상 (minimax 불필요)
python src/analyze_v2.py exp3_v2_off exp3_v2_on

# 한방 단어 사용률 분석(고정 한방 대 상황 한방), 최적해 평가 표의 선·후공 격차 정리
python src/analyze_kill.py exp3_v2_on ext_daily_on ext_daily_400k
python src/side_gap.py

# 웹 대전 (사람 대 AI, 브라우저에서 http://127.0.0.1:5000 접속, 학습된 모델 필요)
python src/web_app.py

# 학습 곡선, 체크포인트 간 승률 행렬
python src/analyze.py curves ppo_v1_random ppo_v1_selfplay
python src/analyze.py matrix ppo_v1_selfplay 0 words_v1.txt
```

학습 결과는 `runs/<설정 이름>/seed<번호>/`에 저장된다(`eval.jsonl`: 평가 기록, `final.zip`: 최종 모델).

**설정:** `configs/`의 JSON 파일로 정하고, `--set key=값`으로 덮어쓸 수 있다(예: `--set seed=1 total_steps=100000`). 문자열 값은 셸에 따라 따옴표 처리가 까다로우니, 이름을 바꿔야 할 때는 설정 파일을 새로 만드는 편이 안전하다.

학습할 때의 상대는 `opponent`로 정한다: `random` / `greedy` / `killer` / `selfplay`. `selfplay`는 `p_latest`(최근 정책), `p_past`(과거 정책) 비율을 따르고, 나머지는 기준선이다.

## 데이터

`data/words_*.txt`에 정제된 단어 목록이 들어 있다.

| 파일 | 단어 수 | 용도 |
|---|---|---|
| `words_v1_mini.txt` | 35 | minimax와 비교하는 소규모 어휘 |
| `words_v1_43.txt`, `words_v1_69.txt`, `words_v1_80.txt` | 43, 69, 80 | minimax로 모든 시작 단어를 풀 수 있는 소규모 어휘 |
| `words_v1.txt` | 158 | 기준선 대비 평가 |
| `words_v2.txt` | 5,015 | 두음법칙 적용 등 큰 어휘 |
| `words_holdout.txt` | 1,959 | 평가 전용(학습에 사용하지 않음) |
| `words_full_core2.txt` | 12,674 | 정제된 전체 후보 |

단어 목록을 다시 만들려면 우리말샘 전체 내려받기 JSON을 `data/raw/`에 풀고(약 1.9GB, 저장소에는 포함되어 있지 않음) 실행한다.
```
python src/data_build.py
```
필터 단계별 개수를 기대값과 대조하고 `data/words_*.txt`와 `data/README.md`를 만든다.

출처: 국립국어원 우리말샘 (CC BY-SA 2.0 KR). 용례는 사용하지 않는다.

## 구성

| 파일 | 역할 |
|---|---|
| `src/env.py` | 게임 엔진 `WordChainCore`, Gymnasium 환경 `WordChainEnv` |
| `src/rules.py` | 두음법칙 |
| `src/baselines.py` | Random / Greedy-Min / Killer-First |
| `src/minimax.py` | 소규모 어휘 완전 탐색 |
| `src/evaluate.py` | 대전 평가(선·후공, 윌슨 신뢰구간) |
| `src/selfplay.py` | 정책 풀, 상대 샘플링 |
| `src/train.py` | MaskablePPO 학습 |
| `src/run_seeds.py` | 설정 하나를 여러 시드로 순서대로 학습(이미 끝난 시드는 건너뜀) |
| `src/summarize.py` | 설정별 기준선 상대 승률(학습 중 마지막 평가)의 시드 평균 ± 표준편차 표 |
| `src/side_gap.py` | 최적해 평가 표를 모아 선공·후공별 이론 상한과의 격차 정리(`results/side_gap.md`) |
| `src/analyze_kill.py` | 한방 단어 사용률을 고정 한방과 상황 한방으로 나눠 분석(`results/kill_analysis.md`) |
| `src/analyze.py` | 학습 곡선, 체크포인트 승률 행렬 |
| `src/eval_minimax.py` | 학습한 정책 하나를 최적 정책(minimax)과 비교 |
| `src/eval_minimax_batch.py` | 여러 학습 결과를 minimax로 한 번에 평가해 설정별 표 생성 |
| `src/reward_compare.py` | 보상 설계 비교(수렴 속도, 탐욕 쪽으로 쏠림 지표) |
| `src/analyze_v2.py` | 큰 어휘 학습 결과 분석(두음법칙 켬/끔 비교, minimax 불필요) |
| `src/head2head.py` | 모델끼리 직접 대전 총당 승률표 |
| `src/vocab_familiarity.py` | 단어 일상성(뜻풀이 말뭉치 빈도) 집계·점검, 일상어 목록 `words_daily.txt` 생성 |
| `src/build_definitions.py` | 웹 대전에 보여 줄 단어 뜻풀이를 우리말샘에서 추출(`data/definitions.json` 생성) |
| `src/game_session.py` | 사람 대 AI 대전 로직(상대 선택지 수, 최적해 판정) |
| `web/fonts/` | 웹 대전 화면 글꼴 Pretendard(SIL OFL 1.1, `LICENSE.txt` 포함) |
| `src/web_app.py`, `web/index.html` | 웹 서버(Flask)와 화면 |
| `src/build_structure_vocab.py` | 선공 필승 비율이 다른 소규모 어휘 탐색 |
| `src/analyze_*.py` | 관측 모호성, minimax 한계, 두음법칙·상대 유형 분석 |
| `src/data_build.py` | 우리말샘 JSON에서 단어 목록 생성 |
| `src/build_solvable_vocab.py` | minimax로 풀 수 있는 소규모 어휘 생성, 선공 필승 비율 계산 |
| `models/` | 웹 대전용으로 저장소에 올린 학습 모델 4개(`ext_daily_400k`, `exp3_v2_on`, `exp2_69_used`, `exp1_M`, 시드 0, 약 59MB). `runs/`는 올리지 않는다. |
| `tests/` | 환경·규칙·자기 대전 테스트 |
| `configs/` | 학습 설정 |
