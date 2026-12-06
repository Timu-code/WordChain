<div align="center">

학습한 AI를 규칙 기반 전략과 겨루게 한다.단어가 80개 이하인 작은 어휘에서는 **최적 전략(minimax)** 과 비교해, 이길 수 있는 판에서 필승 수를 얼마나 찾는지까지 잰다.

- **직접 두기:** 설치 없이 [웹 페이지](https://timu-code.github.io/WordChain/)에서, 내 PC에서는 `run.bat`·`run.sh`나 터미널(`play_cli.py`)로.
- **학습 없이 바로:** 학습한 모델이 `models/`에 들어 있다.
- **재현 가능:** 설정은 `configs/`, 결과는 `results/`에 있다.
- **범위:** 우리말샘 일반어 **명사**만 쓰는 끝말잇기

## 시작하기

쓰려는 방법에 따라 셋 중 하나를 고른다. 모두 같은 모델과 단어 목록을 쓰고, 같은 설정·시드면 같은 판이 나온다.

| 방법                                               | 필요한 것      | 이럴 때                                      |
| -------------------------------------------------- | -------------- | -------------------------------------------- |
| [웹 페이지](https://timu-code.github.io/WordChain/) | 브라우저만     | 바로 한 판 두어 보기. PC·휴대폰 모두 된다   |
| 실행 파일(`run.bat`, `run.sh`)                 | Python, 저장소 | 내 PC에서 웹 화면으로 두기. AI 응답이 빠르다 |
| 직접 설치                                          | Python, 저장소 | 터미널 대전, 테스트, 학습·평가 재현         |

### 설치 없이: 웹 페이지

[timu-code.github.io/WordChain](https://timu-code.github.io/WordChain/)을 연다.
게임 코드가 브라우저 안의 Python([Pyodide](https://pyodide.org))으로 돌기 때문에 서버가 없다. 처음 열 때 몇 초 동안 불러오고, AI의 한 수도 기기에 따라 몇 초 걸린다.

### 내 PC에서: 실행 파일

[Python 3.12](https://www.python.org)(3.10–3.12)를 설치하고 저장소를 받은 뒤, 실행 파일 하나만 실행한다.
처음 한 번은 가상환경(`.venv`)과 라이브러리를 설치하고(2~5분), 그다음부터는 바로 웹이 뜨고 브라우저가 `http://127.0.0.1:5000`을 연다. 화면은 웹 페이지와 같고, 계산을 내 PC의 Python이 해서 더 빠르다.

| 운영체제     | 실행                                                                              |
| ------------ | --------------------------------------------------------------------------------- |
| Windows      | `run.bat` 더블클릭                                                              |
| macOS·Linux | 터미널에서 `./run.sh` (Ubuntu·Debian은 먼저 `sudo apt install python3-venv`) |

서버는 내 PC(`127.0.0.1`)에서만 열린다. 끝내려면 창을 닫거나 `Ctrl+C`를 누른다.

### 직접 설치하기

터미널 대전이나 실험 재현은 직접 설치한다. torch는 CPU 버전이면 충분하다.

```
git clone https://github.com/Timu-code/WordChain.git
cd WordChain

# Windows
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest tests -q        # 설치 확인
.venv\Scripts\python src/play_cli.py           # 터미널에서 AI와 한 판
.venv\Scripts\python src/web_app.py            # 웹 → http://127.0.0.1:5000

# macOS·Linux (macOS는 torch 줄 없이 바로 requirements.txt)
python3.12 -m venv .venv
.venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest tests -q
.venv/bin/python src/play_cli.py
.venv/bin/python src/web_app.py
```

아래 명령의 `python`은 가상환경의 Python(`.venv\Scripts\python`, macOS·Linux는 `.venv/bin/python`)이다.

## 터미널에서 AI와 두기

```
python src/play_cli.py                                 # 일상어 6,981단어, 상대 AI, 내가 먼저
python src/play_cli.py --words v35 --second            # 35단어, AI가 먼저
python src/play_cli.py --opponent greedy --seed 7      # 규칙 기반 상대, 같은 시드는 같은 판
```

단어를 입력하면 AI가 응답한다. `?`는 이을 수 있는 단어 보기, `q`는 그만두기다.

```
══════════════════════════════════════════════════════
                     끝 말 잇 기
      AI와 대결  |  단어 6,981개  |  시드 204987
══════════════════════════════════════════════════════
      ?  이을 수 있는 단어 보기     q  그만두기

  시작  채광
      뜻  창문 따위를 내어 햇빛을 비롯한 광선을 받아
          들임.

─── 1턴 ──────────────────────────────────────────────
  이을 글자  광

  나  광산
      뜻  광물을 캐내는 곳.
  AI  산악
      뜻  높고 험준하게 솟은 산들.

─── 2턴 ──────────────────────────────────────────────
  이을 글자  악

  나  악마
      뜻  남을 못살게 구는 아주 악독한 사람을
          비유적으로 이르는 말.
  AI  마을        한방 단어!
      뜻  주로 시골에서, 여러 집이 모여 사는 곳.

══════════════════════════════════════════════════════
                       패 배 !
              내가 이을 단어가 없습니다.

             마지막 단어  마을  |  총 4수
               다시 두기  --seed 204987
══════════════════════════════════════════════════════
```

- 단어마다 뜻풀이가 나온다.
- 상대가 이을 수 없게 만든 **한방 단어**를 표시한다.
- 35·69단어에서는 최적 전략 기준 **이기는 수/지는 수**도 보여 준다.
- 없는 단어, 이미 쓴 단어, 이을 수 없는 단어는 이유를 알려 주고 다시 입력받는다.
- 끝나면 승패와 같은 판을 다시 두는 `--seed`를 알려 준다.

<details>
<summary><b>옵션 전체 보기</b></summary>

| 옵션           | 값                                               | 설명                                                                             |
| -------------- | ------------------------------------------------ | -------------------------------------------------------------------------------- |
| `--words`    | `daily`(기본), `v2`, `v69`, `v35`        | 단어 목록(6,981 / 5,015 / 69 / 35단어). 69·35단어는 연구용이라 낯선 단어가 많다 |
| `--opponent` | `ai`(기본), `greedy`, `killer`, `random` | 학습한 AI, 탐욕형, 한방 우선형, 무작위                                           |
| `--second`   |                                                  | AI가 먼저 둔다                                                                   |
| `--start`    | 단어                                             | 시작 단어(기본은 자동)                                                           |
| `--seed`     | 정수                                             | 같은 시드는 같은 판                                                              |
| `--delay`    | 초(기본 2.0)                                     | AI가 "생각 중..." 뒤 단어를 쓰는 연출 시간(0이면 바로 둔다)                      |
| `--stats`    |                                                  | 수마다 상대에게 남은 선택지 수를 보여 준다                                       |
| `--no-color` |                                                  | 색을 쓰지 않는다                                                                 |

</details>

## 주요 결과

단어 35–80개 어휘, 시드 3개, 최적해 상대 평가.
최적 상대에게는 완벽한 정책도 선·후공을 번갈아 두면 약 50%밖에 못 이긴다.
그래서 숫자는 **50%에 얼마나 가까운가**로 읽는다.

| 질문                                         | 결과                                                                                                                                                                             |
| -------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **① 자기 대전이 도움이 되나?**35단어  | 무작위 상대만: 15.4%규칙 기반 상대를 섞으면: 26.8%자기 정책만: 17.8% (효과가 구분되지 않는다)→ [`minimax_eval.md`](results/minimax_eval.md)                                    |
| **② 무엇이 부족한가?**43–80단어      | 단어별 사용 여부를 관측에 넣으면이기는 수를 고르는 비율이 86–95% → 96.8–99.5%정보 부족이 격차의 주된 원인이다→ [`minimax_eval_exp2_69.md`](results/minimax_eval_exp2_69.md) |
| **③ 두음법칙**5,015단어               | 켜면 한방 단어가 10.5% → 2.4%로 줄고선·후공 승률 차이도 줄어든다(Greedy-Min 상대 91/17% → 96/68%)→ [`exp3_analysis.md`](results/exp3_analysis.md)                           |
| **④ 중간 보상이 필요한가?**35·69단어 | λ=0.05: 효과 없음λ=0.2: 탐욕 쪽 편향 (69단어에서 탐욕 함정 선택률 21% → 34%)→ [`reward_compare_exp4_l20.md`](results/reward_compare_exp4_l20.md)                            |
| **관측 압축**5,015단어                 | 관측 1,330 → 117·132차원으로 줄여도 기준선 상대 성능은 같고학습 시간은 약 18% 줄었다→ [`cmp_analysis.md`](results/cmp_analysis.md)                                           |

그림은 `results/figures/`에 있다.

## 한계와 향후 과제

- **최적해 비교는 작은 어휘뿐**
  - minimax는 메모리를 많이 써서 단어 80개 이하에서만 돌린다.
  - 5,015·6,981단어는 기준선 상대 승률로만 평가한다.
- **시드 3개:** 설정마다 3개의 평균이라 작은 차이는 구분되지 않는다.
- **연구용 어휘**
  - 35·69단어 목록은 최적해로 풀기 위해 글자를 좁혀 만들어 낯선 단어가 많다.
  - 사람이 두기에는 일상어 목록(6,981단어)이 맞다.
- **향후 과제:** 난이도 조절, 학습 과정 재생, 일상어 소형 목록(최적해 판정용), 추론 시 탐색

## 게임과 학습

- **게임**
  - 번갈아 단어를 잇고, 이을 단어가 없는 쪽이 진다.
  - 이미 쓴 단어는 다시 못 쓴다.
  - 두음법칙을 켜고 끌 수 있다.
- **관측**
  - 이어야 할 글자, 글자별 "이 글자로 끝내면 상대에게 남는 단어 수", 진행도, 선공 여부
  - 선택하면 단어별 사용 여부를 덧붙인다(`used_obs`).
- **행동:** 단어 하나. 둘 수 없는 단어는 행동 마스킹으로 제외한다.
- **보상**
  - 승리 +1, 패배 −1
  - 선택하면 상대 선택지를 줄이는 수에 작은 중간 보상을 준다(`shaping_lambda`).
- **학습:** MaskablePPO. 자기 대전 상대는 최근 정책 50%, 과거 정책 30%, 규칙 기반 상대 20%.
- **비교 상대**
  - Random
  - Greedy-Min: 상대에게 남는 단어가 가장 적은 수
  - Killer-First: 한방 단어 우선
  - Minimax: 최적, 80단어 이하
- **평가**
  - 기준선 상대 승률(보조)
  - 최적해 상대 승률과 승리 수 선택 비율(80단어 이하의 주 지표)
  - 모델끼리 직접 대전
- **기술**
  - Python, PyTorch, Stable-Baselines3 / sb3-contrib(MaskablePPO), Gymnasium, NumPy
  - 웹 대전은 서버 없이 브라우저에서 Pyodide로 같은 게임 코드를 돌린다(GitHub Pages).

## 실험과 결과 파일

모두 시드 3개. 설정은 `configs/`, 결과는 `results/`에 있다.

| 실험                      | 설정                                                 | 결과 파일                                                      |
| ------------------------- | ---------------------------------------------------- | -------------------------------------------------------------- |
| ① 상대 구성 (35단어)     | `exp1_R` `exp1_B` `exp1_P` `exp1_M`          | `minimax_eval.md`, `h2h_exp1.md`                           |
| ② 관측 설계 (35–80단어) | `exp2_<단어수>_<agg\|used>`                         | `minimax_eval_exp2_*.md`, `h2h_exp2_*.md`                  |
| ③ 두음법칙 (5,015단어)   | `exp3_v2_off` `exp3_v2_on` `exp3_used_on`      | `exp3_analysis*.md`, `h2h_exp3_5015.md`                    |
| ④ 보상 설계 (35·69단어) | `exp4_<35\|69>_<s00\|s05\|s20>`                       | `reward_compare_exp4_l20.md`, `minimax_eval_exp4_*_l20.md` |
| 어휘 사다리 (158단어)     | `lad_158_<agg\|used>`                               | `h2h_lad_158.md`                                             |
| 구조 확인 (33–36단어)    | `str_<p52\|p68\|p84>_<agg\|used>`                     | `minimax_eval_structure.md`                                  |
| 일상어 (6,981단어)        | `ext_daily_on` `ext_daily_400k`                  | `ext_daily_analysis.md`, `kill_analysis.md`                |
| 장기 학습 (100만 스텝)    | `exp1_M_1m` `exp2_35_used_1m` `exp2_69_agg_1m` | `minimax_eval_35_1m.md`, `minimax_eval_69_1m.md`           |
| 관측 압축 (5,015단어)     | `exp3_v2_on` `cmp_v2_<jamo\|topm>`                | `cmp_analysis.md`, `cmp_kill.md`, `h2h_cmp_v2.md`        |

설정 이름의 뜻: `agg`는 기본 관측, `used`는 단어별 사용 여부를 덧붙인 관측, `s00`은 승패 보상만, `s05`·`s20`은 중간 보상(λ=0.05, 0.2), `jamo`·`topm`은 압축 관측(`obs_mode`).
전체 요약은 `results/baseline_summary.md`와 `results/side_gap.md`에 있다.

## 학습과 평가 돌리기

아래 `python`은 `.venv\Scripts\python`이다. 설정은 `configs/*.json`이고 `--set key=값`으로 덮어쓴다(예: `--set seed=1 total_steps=100000`).

```
# 학습 (결과: runs/<설정>/seed<번호>/)
python src/train.py --config configs/exp1_M.json
python src/run_seeds.py --config configs/exp1_M.json --seeds 0 1 2

# 평가
python src/summarize.py exp1_R exp1_B exp1_P exp1_M           # 기준선 상대 결과 표
python src/eval_minimax_batch.py exp1_R exp1_B exp1_P exp1_M  # 최적해 상대 평가
python src/head2head.py str_p52_agg str_p52_used              # 모델끼리 직접 대전

# 그림
python src/report_figures.py                                  # → results/figures/
```

분석 스크립트(`analyze_*.py`, `reward_compare.py`, `side_gap.py`)는 아래 실험별 결과 파일을 만든다.

## 데이터

`data/` 아래 단어 목록과 뜻풀이. 출처는 국립국어원 [우리말샘](https://opendict.korean.go.kr)(CC BY-SA 2.0 KR)이고 용례 문장은 쓰지 않는다.

- `words_v1_*.txt`(mini·43·69·80): 최적해로 풀 수 있는 35–80단어 어휘
- `words_str_p52·p68·p84.txt`: 선공 필승 비율이 다른 33–36단어 어휘
- `words_v1.txt`(158단어): 어휘 사다리
- `words_v2.txt`(5,015단어): 큰 어휘
- `words_daily.txt`(6,981단어): 일상어 목록, 웹·터미널 대전 기본
- `definitions.json`(11,196개): 뜻풀이. 같은 철자의 뜻이 여럿이면 용례가 가장 많은 뜻을 쓴다.

목록을 다시 만들려면 우리말샘 전체 내려받기 JSON을 `data/raw/`에 풀고 `src/data_build.py`, `src/vocab_familiarity.py`, `src/build_definitions.py`를 차례로 실행한다.

## 폴더 구성

```
run.bat, run.sh  웹 대전 실행 파일 (Windows / macOS·Linux)
src/        게임·규칙·기준선·최적해, 학습, 평가·분석, 데이터 생성, 대전(play_cli, game_session)
models/     대전용 학습 모델
configs/    학습 설정
data/       단어 목록과 뜻풀이
results/    결과 표와 그림
tests/      테스트
web/        웹 대전 화면
runs/       학습 결과(저장소에 올리지 않음)
```

## 라이선스

- **코드:** [MIT](LICENSE)
- **단어 목록과 뜻풀이(`data/`):** 국립국어원 우리말샘 기반, CC BY-SA 2.0 KR(같은 조건으로 공유). 출처 표시 필요.
- **글꼴(`web/fonts/`):** Pretendard, SIL Open Font License 1.1
