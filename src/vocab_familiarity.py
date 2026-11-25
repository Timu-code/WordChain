"""어휘 목록에 일상에서 쓰지 않는 단어가 얼마나 있는지 재고, '흔한 단어' 기준을 검증한다.

우리말샘에는 빈도·난이도 등급이 없으므로 다음을 쓴다.
  - 뜻풀이 말뭉치 빈도: 전체 의미 항목(약 123만 개)의 뜻풀이 문장에서 단어가 조사와 함께 등장한 횟수.
    일상어일수록 다른 단어의 뜻풀이에 자주 나온다는 가정(검증은 report에서 한다).
  - 용례 존재, 의미 개수, 번역 존재, 분야(전문어 여부), 어종(고유어/한자어/외래어)

사용:
  python src/vocab_familiarity.py scan     # data/raw 전체를 읽어 data/vocab_stats.json 생성(수 분)
  python src/vocab_familiarity.py report   # results/vocab_familiarity.md 생성
용례 문장은 저장하지 않는다(존재 여부만 사용). 출처: 국립국어원 우리말샘 (CC BY-SA 2.0 KR).
"""
import glob
import json
import os
import re
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from env import ROOT, load_words  # noqa: E402

RAW = os.path.join(ROOT, "data", "raw")
CACHE = os.path.join(ROOT, "data", "vocab_stats.json")   # data/raw 밖에 둔다(raw/*.json은 원본만 읽는 스크립트가 있음)
HANGUL = re.compile(r"[가-힣]+")
PART = set("은 는 이 가 을 를 의 에 도 로 와 과 만 나 로서 로써 으로 에서 에게 에는 에도 에만 이나 이다 이라 이란 이며 이고 인 일 인데 이면 처럼 "
           "보다 부터 까지 마다 조차 라도 이라도 에서는 으로는 에서도 으로도 에게는 이었다 였다 으로서 이므로 이지만 입니다 임 이었던 인지 이기 "
           "이라는 이라고 라고 라는 라 란 에서의 으로의 에의 과의 와의 이나마 이든 이든지 에게서 한테".split())
MAXLEN = 7


def scan():
    files = sorted(glob.glob(os.path.join(RAW, "*.json")))
    info = {}
    for path in files:                               # 1) data_build.py와 같은 필터로 후보 단어와 속성을 모은다
        items = json.load(open(path, encoding="utf-8"))["channel"]["item"]
        for it in items:
            wi, si = it["wordinfo"], it["senseinfo"]
            w = wi.get("word")
            if wi.get("word_unit") != "어휘" or si.get("pos") != "명사" or si.get("type") != "일반어" or "region_info" in si:
                continue
            if not re.fullmatch(r"[가-힣]{2,}", w or ""):
                continue
            d = info.setdefault(w, dict(senses=0, ex=0, trans=0, plain=0, plain_ex=0, cats=[], wtype=wi.get("word_type") or ""))
            d["senses"] += 1
            d["ex"] |= bool(si.get("example_info"))
            d["trans"] |= bool(si.get("translation_info"))
            if not si.get("cat_info"):               # 분야가 붙지 않은 일반 뜻
                d["plain"] = 1
                d["plain_ex"] |= bool(si.get("example_info"))
            for c in si.get("cat_info", []):
                if c["cat"] not in d["cats"]:
                    d["cats"].append(c["cat"])
        print("1단계", os.path.basename(path), len(info), flush=True)
        del items
    cand = set(info)
    cnt = Counter()
    for path in files:                               # 2) 모든 의미 항목의 뜻풀이에서 후보 단어의 등장 횟수를 센다
        items = json.load(open(path, encoding="utf-8"))["channel"]["item"]
        for it in items:
            for run in HANGUL.findall(it["senseinfo"].get("definition", "")):
                n = len(run)
                for L in range(2, min(n, MAXLEN) + 1):
                    p = run[:L]
                    if p in cand and (L == n or run[L:] in PART):
                        cnt[p] += 1
        print("2단계", os.path.basename(path), flush=True)
        del items
    for w, d in info.items():
        d["freq"] = cnt.get(w, 0)
    json.dump(info, open(CACHE, "w", encoding="utf-8"), ensure_ascii=False)
    print("저장", CACHE, len(info))


COMMON = ("사과 하늘 나무 학교 바다 사람 친구 컴퓨터 자동차 음식 가족 시간 도시 고양이 비행기 아침 저녁 노래 사랑 여행 병원 은행 시장 공원 의자 "
          "책상 우유 김치 라면 학생 운동 영화 음악 신문 전화 날씨 겨울 여름 과일 거울 지갑 안경 우산 시계 가방 구두 편지 선물").split()


def report():
    info = json.load(open(CACHE, encoding="utf-8"))
    freq = {w: d["freq"] for w, d in info.items()}
    order = sorted(freq, key=lambda w: -freq[w])
    rank = {w: i + 1 for i, w in enumerate(order)}
    N = len(order)
    L = ["# 어휘 일상성 점검", "", f"전체 후보 {N:,}개(우리말샘 한글 2자 이상 일반어 명사). 빈도 = 뜻풀이 말뭉치에서 조사와 함께 등장한 횟수.", ""]
    ok = [w for w in COMMON if w in rank]
    L += ["## 추정 검증: 일상어 {}개의 순위 (전체 {:,}개 중)".format(len(ok), N), "",
          "| 지표 | 값 |", "|---|---|",
          f"| 순위 중앙값 | {int(np.median([rank[w] for w in ok])):,}위 (상위 {100 * np.median([rank[w] for w in ok]) / N:.1f}%) |",
          f"| 상위 10% 이내 | {sum(rank[w] <= N * .1 for w in ok)}개 / {len(ok)}개 |",
          f"| 상위 20% 이내 | {sum(rank[w] <= N * .2 for w in ok)}개 / {len(ok)}개 |",
          f"| 빈도 0 | {sum(freq[w] == 0 for w in ok)}개 |", ""]
    low = [(w, rank[w], freq[w]) for w in ok if rank[w] > N * .2]
    if low:
        L += ["상위 20% 밖의 일상어: " + ", ".join(f"{w}({r:,}위, 빈도 {f})" for w, r, f in low), ""]
    sets = {"v2(웹 대전, 5,015)": load_words("words_v2.txt"), "core2(12,674)": load_words("words_full_core2.txt"),
            "holdout(1,959)": load_words("words_holdout.txt"), "전체(105,525)": order}
    L += ["## 어휘 목록별 일상성", "", "| 목록 | 단어 수 | 빈도 0 | 빈도 5 미만 | 중앙값 순위 백분위 | 용례 있음 | 번역 있음 | 전문 분야 | 한자어 | 고유어 | 외래어 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    DOMAIN = {"의학", "한의학", "식물", "동물", "화학", "물리", "약학", "생물", "지질", "광업", "천문", "해양", "기계", "전기", "전자", "공업", "수산업", "농업", "법률"}
    for name, ws in sets.items():
        ws = [w for w in ws if w in info]
        f = np.array([freq[w] for w in ws]); pr = np.array([rank[w] for w in ws])
        dom = np.mean([bool(set(info[w]["cats"]) & DOMAIN) for w in ws])
        wt = Counter(info[w]["wtype"] for w in ws)
        L.append(f"| {name} | {len(ws):,} | {np.mean(f == 0):.0%} | {np.mean(f < 5):.0%} | {100 * np.median(pr) / N:.0f}% | "
                 f"{np.mean([info[w]['ex'] for w in ws]):.0%} | {np.mean([info[w]['trans'] for w in ws]):.0%} | {dom:.0%} | "
                 f"{wt['한자어'] / len(ws):.0%} | {wt['고유어'] / len(ws):.0%} | {wt['외래어'] / len(ws):.0%} |")
    v2 = [w for w in sets["v2(웹 대전, 5,015)"] if w in info]
    rs = np.random.default_rng(0)
    L += ["", "## v2에서 빈도가 가장 낮은 단어 30개와 무작위 30개", "",
          "낮은 쪽: " + ", ".join(sorted(v2, key=lambda w: freq[w])[:30]), "",
          "무작위: " + ", ".join(rs.choice(v2, 30, replace=False)), ""]
    thr = [1, 3, 5, 10, 20, 50]
    L += ["## 빈도 기준에 따른 남는 단어 수", "", "| 최소 빈도 | v2 | core2 | 전체 |", "|---|---|---|---|"]
    for t in thr:
        L.append(f"| {t} 이상 | {sum(freq[w] >= t for w in v2):,} | {sum(freq[w] >= t for w in sets['core2(12,674)'] if w in freq):,} | {sum(f >= t for f in freq.values()):,} |")
    import random as _r                                     # 일상어 후보 표(일반 뜻 + 그 뜻의 용례 + 빈도 기준)
    from analyze_v2 import vocab_structure
    from data_build import random_game_length
    L += ["", "## 일상어 후보 (일반 뜻이 있고 그 뜻에 용례가 있으며 빈도 기준 이상, 조사·활용형 모양 단어 제외)", "",
          "| 최소 빈도 | 단어 수 | 한방 비율(두음법칙 켬) | 평균 상대 선택지 | 무작위 평균 길이 |", "|---|---|---|---|---|"]
    for t in (10, 20, 40):
        ws = daily_words(info, t)
        s = vocab_structure(ws, True)
        L.append(f"| {t} | {len(ws):,} | {s['dead_ratio']:.1%} | {s['mean_opp']:.1f} | {random_game_length(ws, _r.Random(0), n=1500):.1f} |")
    ws = daily_words(info, 40)
    L += ["", f"`data/words_daily.txt`는 최소 빈도 40으로 만든 {len(ws):,}개 목록이다(`python src/vocab_familiarity.py build 40`).", "",
          "무작위 40개: " + ", ".join(_r.Random(1).sample(ws, 40)), ""]
    open(os.path.join(ROOT, "results", "vocab_familiarity.md"), "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    print("\n".join(L))


STOP = PART | {"이다", "가다", "하다", "있다", "없다", "되다", "같다", "아니다", "그러다", "이러다"}   # 조사·어미와 모양이 같아 빈도가 부풀려지는 단어


FORMS = set("하고 하기 하지 하며 하면 하여 하는 하다가 적은 가하 되어 되고 되는 있는 없는 같은 많은".split())   # 용언 활용형과 모양이 같은 단어


def daily_words(info, min_freq):
    """일상어: 분야가 붙지 않은 일반 뜻이 있고(그 뜻에 용례가 있고) 빈도가 min_freq 이상인 단어."""
    return sorted(w for w, d in info.items() if d["plain"] and d["plain_ex"] and d["freq"] >= min_freq and w not in STOP and w not in FORMS)


def build(min_freq=40):
    info = json.load(open(CACHE, encoding="utf-8"))
    ws = daily_words(info, min_freq)
    nlc = "\n"
    with open(os.path.join(ROOT, "data", "words_daily.txt"), "w", encoding="utf-8", newline=nlc) as f:
        f.write(nlc.join(ws) + nlc)
    print(f"data/words_daily.txt: {len(ws):,}개 (빈도 {min_freq} 이상)")


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"scan": scan, "report": report, "build": lambda: build(int(sys.argv[2]) if len(sys.argv) > 2 else 40)}[cmd]()
