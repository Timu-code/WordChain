# WordChain

[![tests](https://github.com/Timu-code/WordChain/actions/workflows/tests.yml/badge.svg)](https://github.com/Timu-code/WordChain/actions/workflows/tests.yml)

자기 대전(self-play) PPO로 학습한 **한국어 끝말잇기 AI**.
규칙 기반 전략과 비교하고, 단어가 80개 이하인 작은 어휘에서는 **최적 전략(minimax)** 과 비교해 "이길 수 있는 판에서 필승 수를 얼마나 찾는가"까지 잰다.

같은 게임 코드가 브라우저에서도 돌아, 서버 없이 사람이 AI와 직접 둘 수 있다.

![웹 대전 화면: 이기는 수·지는 수 판정, 단어 뜻, AI 해설](results/figures/fig6_web.png)

## 주요 결과

단어 35–80개 어휘, 시드 3개, 최적해 상대 평가. 최적 상대에게는 완벽한 정책도 선·후공을 번갈아 두면 약 50%밖에 못 이긴다. 그래서 숫자는 **50%에 얼마나 가까운가**로 읽는다.

| 질문 | 결과 |
|---|---|
| **① 자기 대전이 도움이 되나?**<br>35단어 | 무작위 상대만 15.4% → 규칙 기반 상대를 섞으면 26.8%. 자기 정책만(17.8%)은 효과가 구분되지 않는다.<br>→ [`minimax_eval.md`](results/minimax_eval.md) |
| **② 무엇이 부족한가?**<br>43–80단어 | 단어별 사용 여부를 관측에 넣으면 이기는 수를 고르는 비율이 86–95%에서 96.8–99.5%로 오른다. 정보 부족이 격차의 주된 원인이다.<br>→ [`minimax_eval_exp2_69.md`](results/minimax_eval_exp2_69.md) |
| **③ 두음법칙**<br>5,015단어 | 켜면 한방 단어가 10.5% → 2.4%로 줄어 게임이 길고 균형 잡힌다.<br>→ [`exp3_analysis.md`](results/exp3_analysis.md) |
| **④ 중간 보상이 필요한가?**<br>35·69단어 | λ=0.05는 효과가 없고, λ=0.2는 탐욕 쪽 편향을 만든다(69단어에서 탐욕 함정 선택률 21% → 34%).<br>→ [`reward_compare_exp4_l20.md`](results/reward_compare_exp4_l20.md) |
| **큰 어휘의 관측 압축**<br>5,015단어 | 관측 1,330 → 117·132차원으로 줄여도 기준선 상대 성능이 같고, 학습 시간은 약 18% 줄었다.<br>→ [`cmp_analysis.md`](results/cmp_analysis.md) |

그림은 `results/figures/`에 있다(생성: `src/report_figures.py`).

## 시작하기

Python 3.10–3.12가 필요하다. 아래 명령은 저장소 최상위 폴더에서 실행한다(Windows 기준).

```
git clone https://github.com/Timu-code/WordChain.git
cd WordChain
py -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt

.venv\Scripts\python -m pytest tests -q        # 설치 확인
.venv\Scripts\python src/web_app.py            # 웹 대전 → http://127.0.0.1:5000
```

학습한 모델이 `models/`에 들어 있어서 별도 학습 없이 웹 대전을 바로 실행할 수 있다.
서버 없이 브라우저에서 도는 버전은 GitHub Pages에 올릴 수 있다(`deploy/README.md`).
커밋마다 GitHub Actions가 테스트와 브라우저 버전 사이트 만들기를 자동으로 돌린다(학습은 하지 않는다).

## 게임과 학습

- **게임:** 번갈아 단어를 잇고, 이을 단어가 없는 쪽이 진다. 이미 쓴 단어는 다시 못 쓴다. 두음법칙을 켜고 끌 수 있다.
- **관측:** 이어야 할 글자, 글자별 "이 글자로 끝내면 상대에게 남는 단어 수", 진행도, 선공 여부. 선택하면 단어별 사용 여부를 덧붙인다(`used_obs`).
- **행동:** 단어 하나. 둘 수 없는 단어는 행동 마스킹으로 제외한다.
- **보상:** 승리 +1, 패배 −1. 선택하면 상대 선택지를 줄이는 수에 작은 중간 보상을 준다(`shaping_lambda`).
- **학습:** MaskablePPO. 자기 대전 상대는 최근 정책 50%, 과거 정책 30%, 규칙 기반 상대 20%.
- **비교 상대:** Random, Greedy-Min(상대에게 남는 단어가 가장 적은 수), Killer-First(한방 단어 우선), Minimax(최적, 80단어 이하).
- **평가:** 기준선 상대 승률(보조), 최적해 상대 승률과 승리 수 선택 비율(80단어 이하의 주 지표), 모델끼리 직접 대전.

## 사용법

아래 `python`은 `.venv\Scripts\python`이다. 설정은 `configs/*.json`이고, `--set key=값`으로 덮어쓴다(예: `--set seed=1 total_steps=100000`).

```
# 학습 (결과: runs/<설정>/seed<번호>/)
python src/train.py --config configs/exp1_M.json
python src/run_seeds.py --config configs/exp1_M.json --seeds 0 1 2

# 평가
python src/summarize.py exp1_R exp1_B exp1_P exp1_M           # 기준선 상대 결과 표
python src/eval_minimax_batch.py exp1_R exp1_B exp1_P exp1_M  # 최적해 상대 평가
python src/head2head.py str_p52_agg str_p52_used              # 모델끼리 직접 대전
python src/reward_compare.py exp4_35_s00 exp4_35_s05 --bias   # 보상 설계 비교

# 분석과 그림
python src/analyze_v2.py exp3_v2_off exp3_v2_on               # 큰 어휘 분석
python src/analyze_kill.py exp3_v2_on ext_daily_400k          # 한방 단어 사용률
python src/side_gap.py                                        # 선공·후공별 상한 격차
python src/report_figures.py                                  # 그림 → results/figures/
```

## 실험과 결과 파일

모두 시드 3개. 설정은 `configs/`, 결과는 `results/`에 있다.

- **① 상대 구성 (35단어):** 설정 `exp1_R` `exp1_B` `exp1_P` `exp1_M` → `minimax_eval.md`, `h2h_exp1.md`
- **② 관측 설계 (35–80단어):** 설정 `exp2_<단어수>_<agg 또는 used>` → `minimax_eval_exp2_*.md`, `h2h_exp2_*.md`
- **③ 두음법칙 (5,015단어):** 설정 `exp3_v2_off` `exp3_v2_on` `exp3_used_on` → `exp3_analysis*.md`, `h2h_exp3_5015.md`
- **④ 보상 설계 (35·69단어):** 설정 `exp4_<35 또는 69>_<s00, s05, s20>` → `reward_compare_exp4_l20.md`, `minimax_eval_exp4_*_l20.md`
- **어휘 사다리 (158단어):** 설정 `lad_158_agg` `lad_158_used` → `h2h_lad_158.md`
- **구조 확인 (33–36단어):** 설정 `str_<p52, p68, p84>_<agg 또는 used>` → `minimax_eval_structure.md`
- **일상어 목록 (6,981단어):** 설정 `ext_daily_on` `ext_daily_400k` → `ext_daily_analysis.md`, `kill_analysis.md`
- **장기 학습 (100만 스텝):** 설정 `exp1_M_1m` `exp2_35_used_1m` `exp2_69_agg_1m` → `minimax_eval_35_1m.md`, `minimax_eval_69_1m.md`
- **관측 압축 (5,015단어):** 설정 `exp3_v2_on` `cmp_v2_<jamo 또는 topm>` → `cmp_analysis.md`, `cmp_kill.md`, `h2h_cmp_v2.md`

`agg`는 기본 관측, `used`는 단어별 사용 여부를 덧붙인 관측이다. `s00`은 승패 보상만, `s05`·`s20`은 중간 보상(λ=0.05, 0.2)이다. `jamo`·`topm`은 압축 관측(설정의 `obs_mode`)이다.
전체 요약은 `results/baseline_summary.md`와 `results/side_gap.md`에 있다.

## 데이터

`data/` 아래 단어 목록. 출처는 국립국어원 [우리말샘](https://opendict.korean.go.kr)(CC BY-SA 2.0 KR)이고 용례 문장은 쓰지 않는다.

- `words_v1_mini.txt`, `words_v1_43.txt`, `words_v1_69.txt`, `words_v1_80.txt` (35–80단어): 최적해로 풀 수 있는 소규모 어휘
- `words_str_p52.txt`, `words_str_p68.txt`, `words_str_p84.txt` (33–36단어): 선공 필승 비율이 다른 소규모 어휘
- `words_v1.txt` (158단어): 어휘 사다리
- `words_v2.txt` (5,015단어): 큰 어휘
- `words_daily.txt` (6,981단어): 일상어 목록, 웹 대전 기본
- `definitions.json` (11,196개): 웹 대전 단어 뜻풀이

단어 목록을 다시 만들려면 우리말샘 전체 내려받기 JSON을 `data/raw/`에 풀고 실행한다.

```
python src/data_build.py                   # 단어 목록
python src/vocab_familiarity.py scan       # 단어 일상성 집계
python src/vocab_familiarity.py build 40   # 일상어 목록
python src/build_definitions.py            # 뜻풀이
```

## 폴더 구성

```
src/        게임·규칙·기준선·최적해(env, rules, baselines, minimax), 학습(train, selfplay),
            평가·분석(evaluate, eval_minimax*, head2head, analyze*, report_figures),
            데이터(data_build, vocab_familiarity, build_definitions),
            웹 대전(web_app, game_session, web_api, build_site, export_policy)
web/        웹 대전 화면(index.html), 브라우저 실행(pyworker.js), 글꼴(Pretendard, SIL OFL 1.1)
models/     웹 대전용 학습 모델(final.zip)과 numpy용 파일(policy.npz)
configs/    학습 설정
data/       단어 목록
results/    결과 표와 그림
tests/      테스트
deploy/     웹 대전 배포 안내(GitHub Pages)
.github/    자동 테스트(tests.yml), 웹 배포(pages.yml)
runs/       학습 결과(저장소에 올리지 않음)
```

## 라이선스

- **코드:** [MIT](LICENSE)
- **단어 목록과 뜻풀이(`data/`):** 국립국어원 우리말샘 기반, CC BY-SA 2.0 KR(같은 조건으로 공유). 출처 표시 필요.
- **글꼴(`web/fonts/`):** Pretendard, SIL Open Font License 1.1
