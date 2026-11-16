# wordchain-rl

자기 대전 PPO(+ 불가능한 행동 마스킹)를 이용한 한국어 끝말잇기 AI.

## 프로젝트 소개

**목표:** 강화학습 에이전트가 끝말잇기를 하게 만들고, 사람이 만든 규칙 전략·최적 전략과 비교한다.

- **게임:** 두 명이 번갈아 단어를 잇는다. 이미 쓴 단어와 한 글자 단어는 금지이고, 이을 단어가 없는 쪽이 진다. 무승부는 없다.
- **한방 단어:** 그 글자로 시작하는 단어가 (거의) 없어서 상대가 막히는 단어(예: '~륨').
- **상태:** 이어야 할 글자 + 글자별로 아직 안 쓴 단어 수.
- **행동:** 이어야 할 글자로 시작하는 미사용 단어 1개. 낼 수 없는 단어는 미리 막는다(**행동 마스킹**).
- **보상:** 승리 +1 / 패배 −1.
- **학습:** PPO + 행동 마스킹. 상대는 과거의 자기 정책과 기준선을 섞어서 쓴다(**자기 대전**).

**기준선(비교 상대)**
| 이름 | 규칙 |
|---|---|
| Random | 낼 수 있는 단어 중 무작위 |
| Greedy-Min | 단어를 낸 뒤 상대에게 이을 단어가 가장 적게 남는 단어 |
| Killer-First | 상대가 이을 수 없는 단어(한방 단어)가 있으면 그것, 없으면 무작위 |
| Minimax | 가능한 모든 수순을 끝까지 탐색한 최적 전략. 어휘가 작을 때(수십~80단어)만 계산 가능 |

**평가:** 상대당 1,000판, 선공/후공 승률을 따로 본다(시작 단어에 따라 선공 또는 후공이 유리할 수 있다).

**단어 데이터:** 국립국어원 우리말샘의 명사를 정제한 목록이 `data/words_*.txt`에 있다. `words_v1_mini.txt`(35단어)는 minimax와 비교하는 소규모 어휘이고, `words_v1.txt`(158단어), `words_v2.txt`(5,015단어)는 더 큰 어휘다.

## 시작하기 (새 팀원용)

1. **저장소 받기**
   ```
   git clone <저장소 주소>
   cd wordchain-rl
   ```
2. **가상환경과 라이브러리 설치** (Python 3.10~3.12, 개발은 3.12.7에서 진행)
   ```
   py -m venv .venv
   .venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
   .venv\Scripts\python -m pip install -r requirements.txt
   ```
   GPU는 필요 없다(CPU만 사용).
3. **설치 확인**
   ```
   .venv\Scripts\python -m pytest tests -q
   ```
   `41 passed`가 나와야 한다.
4. **스모크 학습** (약 1분, 기존 결과를 덮어쓰지 않도록 `seed=99` 사용)
   ```
   .venv\Scripts\python src/train.py --config configs/ppo_v1_random.json --set total_steps=40000 eval_every=20000 seed=99
   ```
   `runs/ppo_v1_random/seed99/eval.jsonl`의 Random 상대 승률이 95% 안팎이면 정상이다.
5. **읽는 순서:** 이 README → `src/env.py`(게임 엔진) → `src/baselines.py` → `src/train.py`.

- **데이터는 이미 들어 있다.** `data/words_*.txt`를 그대로 쓴다. 사전 원본(`data/raw/`, 약 1.77GB)은 저장소에 없고, 단어 목록을 다시 만들 때만 필요하다(아래 "데이터").
- **`runs/`(체크포인트·로그)는 저장소에 없다.** 학습 곡선과 승률 행렬(`analyze.py`)은 직접 학습한 결과로 만든다.
- **minimax 평가는 메모리를 많이 쓴다**(35단어에서도 수백 MB). 여러 개를 동시에 돌리지 않는다.

## 협업 규칙
- `main`은 항상 `pytest tests`가 통과하는 상태로 둔다. 작업은 별도 브랜치에서 하고, 합치기 전에 상대가 검토한다.
- `src/`의 파일마다 소유자가 있다. 소유자가 아니면 먼저 알린 뒤 브랜치에서 수정한다.
- 관측 벡터, 행동 인덱스, 설정 키, `act(core)` 인터페이스는 둘이 합의해야만 바꾼다.
- 실험을 시작하기 전에 `git tag exp1-start`처럼 태그를 붙이고, 결과 표에 태그 이름을 적는다.
- `data/raw/`, `runs/`, `.venv/`는 올리지 않는다.

## 데이터 (원본에서 다시 만들 때)
1. 우리말샘 전체 내려받기 JSON zip을 `data/raw/`에 푼다(25개 파일, 약 1.9GB).
2. `python src/data_build.py` — 필터 단계별 개수를 기대값과 대조하고 `data/words_*.txt`, `data/README.md`를 만든다.

출처: 국립국어원 우리말샘 (CC BY-SA 2.0 KR). 용례는 사용하지 않는다.

## 실행 (프로젝트 폴더에서, venv 파이썬 사용)
```
python -m pytest tests -q                         # 환경·규칙 테스트
python src/run_baselines.py                       # 기준선 승률표, minimax (results/baseline_matrix.csv, 수 분 소요)
python src/train.py --config configs/ppo_v1_random.json
python src/train.py --config configs/ppo_v1_selfplay.json
python src/analyze.py curves ppo_v1_random ppo_v1_selfplay
python src/analyze.py matrix ppo_v1_selfplay 0 words_v1.txt
```
`--set key=JSON값`으로 설정을 덮어쓸 수 있다(예: `--set seed=1 total_steps=100000`). 문자열 값은 셸에 따라 따옴표 처리가 까다로우니, 이름(`name`)을 바꿔야 할 때는 `configs/`에 설정 파일을 새로 만드는 편이 안전하다.

상대 구성은 설정으로 바꾼다: `opponent`는 `random` / `greedy` / `killer` / `selfplay`이고, `selfplay`일 때 `p_latest`(가장 최근 정책), `p_past`(과거 정책) 비율을 정하며 나머지는 기준선이다.

## 구성
| 파일 | 역할 |
|---|---|
| `src/rules.py` | 두음법칙 |
| `src/env.py` | 게임 엔진 `WordChainCore`, Gymnasium 환경 `WordChainEnv` |
| `src/baselines.py` | Random / Greedy-Min / Killer-First |
| `src/minimax.py` | 소규모 어휘 완전 탐색 |
| `src/evaluate.py` | 대전 평가(선·후공, 윌슨 신뢰구간) |
| `src/selfplay.py` | 정책 풀, 상대 샘플링 |
| `src/train.py` | MaskablePPO 학습 |
| `src/analyze.py` | 학습 곡선, 체크포인트 승률 행렬 |
| `src/eval_minimax.py` | 학습한 정책과 최적 정책(minimax) 비교 |
| `src/analyze_*.py` | 관측 모호성, minimax 한계, 두음법칙·상대 유형 분석 |
