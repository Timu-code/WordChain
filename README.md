# WordChain

[![tests](https://github.com/Timu-code/WordChain/actions/workflows/tests.yml/badge.svg)](https://github.com/Timu-code/WordChain/actions/workflows/tests.yml)

자기 대전 PPO로 학습한 **한국어 끝말잇기 AI**. 규칙 기반 전략과 비교하고, 단어가 80개 이하인 작은 어휘에서는 **최적 전략(minimax)** 과 비교해 "이길 수 있는 판에서 필승 수를 얼마나 찾는가"까지 잰다.
같은 게임 코드가 브라우저에서도 돌아서, 서버 없이 사람이 AI와 직접 둘 수 있다.

![웹 대전 화면: 이기는 수·지는 수 판정, 단어 뜻, AI 해설](results/figures/fig6_web.png)

## 주요 결과

단어 35~80개 어휘, 시드 3개, 최적해(minimax) 상대 평가. 최적 상대에게는 완벽한 정책도 선·후공을 번갈아 약 50%라, 숫자는 **50%에 얼마나 가까운가**로 읽는다.

| 질문 | 결과 | 파일 |
|---|---|---|
| ① 자기 대전이 도움이 되나? (35단어) | 무작위 상대만 15.4% → 기준선 + 자기 정책 26.8%. 자기 정책만(17.8%)은 효과가 구분되지 않는다. | `results/minimax_eval.md` |
| ② 무엇이 부족한가? (43~80단어) | 단어별 사용 여부를 관측에 넣으면 승리 수 선택이 86~95% → 96.8~99.5%. 정보 부족이 격차의 주된 원인이다. | `results/minimax_eval_exp2_*.md` |
| ③ 두음법칙 (5,015단어) | 켜면 한방 단어가 10.5% → 2.4%로 줄어 게임이 길고 균형 잡힌다. 규칙이 다르면 게임이 달라 승률은 직접 비교하지 않는다. | `results/exp3_analysis.md` |
| ④ 중간 보상이 필요한가? (35·69단어) | λ=0.05는 수렴을 빠르게 하지 않았다. λ=0.2는 탐욕 쪽 편향을 만든다(69단어 탐욕 함정 선택률 21 → 34%). | `results/reward_compare_exp4_l20.md` |
| 큰 어휘의 관측 압축 | 관측 1,330 → 117·132차원으로 줄여도 기준선 상대 성능이 같고 학습 시간이 약 18% 줄었다. | `results/cmp_analysis.md` |

자세한 표와 그림은 `results/`와 `results/figures/`에 있다(그림 번호는 `src/report_figures.py` 참고).

## 게임과 학습 설정

| 항목 | 내용 |
|---|---|
| 게임 | 번갈아 단어를 잇고, 이을 단어가 없는 쪽이 진다. 이미 쓴 단어는 다시 못 쓴다. 두음법칙을 켜고 끌 수 있다. |
| 관측 | 이어야 할 글자 + 글자별로 "이 글자로 끝내면 상대에게 남는 단어 수" + 진행도 + 선공 여부. 선택하면 단어별 사용 여부를 덧붙인다(`used_obs`). |
| 행동 | 단어 하나. 둘 수 없는 단어는 행동 마스킹으로 제외한다. |
| 보상 | 승리 +1, 패배 −1. 선택하면 상대 선택지를 줄일 때 작은 중간 보상(`shaping_lambda`). |
| 학습 | MaskablePPO. 자기 대전 상대는 최근 정책 50%, 과거 정책 30%, 기준선 20%. |

**비교 상대:** Random(무작위), Greedy-Min(상대에게 남는 단어가 가장 적은 수), Killer-First(한방 단어 우선), Minimax(최적, 80단어 이하에서만).

**평가:** 기준선 상대 승률(보조 지표), 최적해 상대 승률과 승리 수 선택 비율(80단어 이하의 주 지표), 모델끼리 직접 대전.

**웹 대전:** 사람이 단어를 두면 AI가 응답하고, 매 수마다 "그 수 뒤 상대에게 남는 선택지"와(작은 어휘는) 이기는 수/지는 수 판정을 보여 준다.

## 시작하기

Python 3.10~3.12가 필요하다. 명령은 저장소 최상위 폴더에서 실행한다.

```
git clone https://github.com/Timu-code/WordChain.git
cd WordChain
py -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt

.venv\Scripts\python -m pytest tests -q        # 설치 확인
.venv\Scripts\python src/web_app.py            # 웹 대전 → http://127.0.0.1:5000
```

웹 대전은 서버 없이 브라우저에서 도는 버전으로 GitHub Pages에도 올릴 수 있다(`deploy/README.md`).

## 사용법

아래 `python`은 `.venv\Scripts\python`을 뜻한다.

```
# 학습 (결과: runs/<설정>/seed<번호>/)
python src/train.py --config configs/exp1_M.json
python src/run_seeds.py --config configs/exp1_M.json --seeds 0 1 2

# 평가
python src/summarize.py exp1_R exp1_B exp1_P exp1_M          # 기준선 상대 결과 표
python src/eval_minimax_batch.py exp1_R exp1_B exp1_P exp1_M # 최적해 상대 평가
python src/head2head.py str_p52_agg str_p52_used             # 모델끼리 직접 대전
python src/reward_compare.py exp4_35_s00 exp4_35_s05 --bias  # 보상 설계 비교

# 분석
python src/analyze_v2.py exp3_v2_off exp3_v2_on              # 큰 어휘 분석
python src/analyze_kill.py exp3_v2_on ext_daily_400k         # 한방 단어 사용률
python src/side_gap.py                                       # 선공·후공별 상한 격차
python src/analyze.py curves exp1_R exp1_B exp1_P exp1_M     # 학습 곡선 그림
python src/report_figures.py                                 # 발표 자료 그림(그림 1~5, 7~11 → results/figures/)
```

커밋마다 GitHub Actions(Windows, Python 3.12)가 테스트와 브라우저 버전 사이트 만들기를 자동으로 돌린다(학습 없이).

설정은 `configs/*.json`으로 정하고 `--set key=값`으로 덮어쓸 수 있다(예: `--set seed=1 total_steps=100000`).

## 실험과 결과 파일

모두 시드 3개. 설정은 `configs/`, 결과는 `results/`에 있다.

| 실험 | 설정 | 결과 파일 |
|---|---|---|
| ① 상대 구성 (35단어) | `exp1_R`, `exp1_B`, `exp1_P`, `exp1_M` | `minimax_eval.md`, `h2h_exp1.md` |
| ② 관측 설계 (35~80단어) | `exp2_<단어수>_<agg\|used>` | `minimax_eval_exp2_*.md`, `h2h_exp2_*.md` |
| ③ 두음법칙 (5,015단어) | `exp3_v2_off`, `exp3_v2_on`, `exp3_used_on` | `exp3_analysis*.md`, `h2h_exp3_5015.md` |
| ④ 보상 설계 (35·69단어) | `exp4_<35\|69>_<s00\|s05\|s20>` | `reward_compare_exp4_l20.md`, `minimax_eval_exp4_*_l20.md`, `h2h_exp4_*_l20.md` |
| 어휘 사다리 (158단어) | `lad_158_agg`, `lad_158_used` | `h2h_lad_158.md` |
| 구조 확인 (33~36단어) | `str_<p52\|p68\|p84>_<agg\|used>` | `minimax_eval_structure.md` |
| 일상어 목록 (6,981단어) | `ext_daily_on`, `ext_daily_400k` | `ext_daily_analysis.md`, `kill_analysis.md` |
| 장기 학습 (1,000,000스텝) | `exp1_M_1m`, `exp2_35_used_1m`, `exp2_69_agg_1m` | `minimax_eval_35_1m.md`, `minimax_eval_69_1m.md` |
| 관측 압축 (5,015단어) | `exp3_v2_on`, `cmp_v2_<jamo\|topm>` | `cmp_analysis.md`, `cmp_kill.md`, `h2h_cmp_v2.md` |
| 전체 요약 | | `baseline_summary.md`, `side_gap.md` |

`agg`는 기본 관측, `used`는 단어별 사용 여부를 덧붙인 관측. `s00`은 승패 보상만, `s05`·`s20`은 중간 보상(λ=0.05, 0.2). `jamo`·`topm`은 압축 관측(설정의 `obs_mode`).

## 데이터

| 파일 | 단어 수 | 용도 |
|---|---|---|
| `words_v1_mini.txt`, `words_v1_43/69/80.txt` | 35, 43, 69, 80 | 최적해로 풀 수 있는 소규모 어휘 |
| `words_str_p52/p68/p84.txt` | 33~36 | 선공 필승 비율이 다른 소규모 어휘 |
| `words_v1.txt` | 158 | 어휘 사다리 |
| `words_v2.txt` | 5,015 | 큰 어휘 |
| `words_daily.txt` | 6,981 | 일상어 목록(웹 대전 기본) |
| `definitions.json` | 11,196 | 웹 대전 단어 뜻풀이 |

다시 만들려면 우리말샘 전체 내려받기 JSON을 `data/raw/`에 풀고 실행한다.
```
python src/data_build.py                   # 단어 목록
python src/vocab_familiarity.py scan       # 단어 일상성 집계
python src/vocab_familiarity.py build 40   # 일상어 목록
python src/build_definitions.py            # 뜻풀이
```

출처: 국립국어원 우리말샘 (CC BY-SA 2.0 KR). 용례 문장은 사용하지 않는다.

## 구성

```
.github/     자동 테스트(tests.yml), 웹 배포(pages.yml)
src/
  env.py  rules.py  baselines.py  minimax.py          게임, 두음법칙, 기준선, 최적해
  train.py  selfplay.py  run_seeds.py                 학습
  evaluate.py  summarize.py  eval_minimax*.py         평가
  head2head.py  reward_compare.py  run_baselines.py
  analyze*.py  side_gap.py  report_figures.py         분석, 발표 자료 그림
  data_build.py  build_*_vocab.py                     데이터
  vocab_familiarity.py  build_definitions.py
  web_app.py  game_session.py  web_api.py            웹 대전(서버)
  build_site.py  export_policy.py                    웹 대전(브라우저 버전, 모델 내보내기)
web/          화면(index.html), 브라우저 실행(pyworker.js), 글꼴(Pretendard, SIL OFL 1.1)
models/       웹 대전용 학습 모델(final.zip)과 numpy용 파일(policy.npz)
deploy/       웹 대전 배포 안내(GitHub Pages)
configs/      학습 설정
results/      결과 표와 그림
tests/        테스트
runs/         학습 결과(저장소에 올리지 않음)
```
