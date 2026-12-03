"""웹 대전에서 보여 줄 단어 뜻풀이를 우리말샘 원본에서 뽑아 data/definitions.json에 저장한다.

입력:  data/raw/*.json (우리말샘 전체 내려받기), 웹 대전이 쓰는 단어 목록(game_session.PRESETS)
출력:  data/definitions.json  {단어: 뜻풀이}
규칙:  단어 목록과 같은 필터(어휘, 명사, 일반어, 지역어 아님)를 통과한 의미를 동음이의어(한자 표기)별로 묶는다.
       용례 수를 흔히 쓰는 정도의 대리 지표로 삼아, 묶음마다 용례가 가장 많은 의미를 하나씩 뽑는다.
       가장 많은 묶음 하나를 쓰고, 용례 수가 그 3분의 1 이상인 다른 묶음이 있으면 최대 MAX_SENSES개까지 ①②로 이어 쓴다.
       긴 뜻풀이는 문장 단위로 MAX_LEN자 안쪽까지만 남긴다. 용례 문장은 저장하지 않는다.
출처:  국립국어원 우리말샘 (CC BY-SA 2.0 KR). 변형물이므로 같은 라이선스로 공유한다.

사용: python src/build_definitions.py
"""
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from env import ROOT, load_words  # noqa: E402
from game_session import PRESETS  # noqa: E402

MAX_LEN = 40
MAX_SENSES = 2


def shorten(text, max_len=MAX_LEN):
    """문장 단위로 max_len자 안쪽까지 남긴다. 첫 문장이 이미 길면 첫 문장을 그대로 둔다."""
    text = re.sub(r"\s+", " ", text).strip()
    sents = re.split(r"(?<=[.다요])\s+(?=[가-힣A-Za-z0-9\"'(])", text)
    out = sents[0]
    for s in sents[1:]:
        if len(out) + 1 + len(s) > max_len:
            break
        out += " " + s
    return out


def join_senses(keys):
    """묶음별 대표 의미(용례 많은 순) 중 MAX_SENSES개. 하나면 그대로, 둘 이상이면 ①②를 붙인다."""
    defs = []
    top = -keys[0][0]
    for n, _, d in keys:
        if defs and (top == 0 or -n < top / 3):
            break
        d = shorten(d)
        if d not in defs:
            defs.append(d)
    defs = defs[:MAX_SENSES]
    return defs[0] if len(defs) == 1 else " ".join(f"{'①②③'[i]} {d}" for i, d in enumerate(defs))


def sense_order(si):
    try:
        return int(si.get("sense_no") or 999)
    except ValueError:
        return 999


def main():
    need = set()
    for p in PRESETS.values():
        need |= set(load_words(p["words"]))
    daily = os.path.join(ROOT, "data", "words_daily.txt")      # 일상어 목록(웹 대전에 추가 예정)
    if os.path.exists(daily):
        need |= set(load_words("words_daily.txt"))
    groups = {}                                # 단어 -> {한자 표기: (-용례 수, 의미 번호, 뜻풀이)}
    files = sorted(glob.glob(os.path.join(ROOT, "data", "raw", "*.json")))
    if not files:
        sys.exit("data/raw 에 JSON 파일이 없습니다.")
    for path in files:
        with open(path, encoding="utf-8") as f:
            items = json.load(f)["channel"]["item"]
        for it in items:
            wi, si = it["wordinfo"], it["senseinfo"]
            w = wi.get("word")
            if w not in need or wi.get("word_unit") != "어휘" or si.get("pos") != "명사" \
                    or si.get("type") != "일반어" or "region_info" in si or not si.get("definition"):
                continue
            hanja = "".join(o.get("original_language", "") for o in wi.get("original_language_info", []))
            key = (-len(si.get("example_info") or []), sense_order(si), si["definition"])
            g = groups.setdefault(w, {})
            if hanja not in g or key < g[hanja]:
                g[hanja] = key
        del items
        print(os.path.basename(path), "누적", len(groups), "/", len(need), flush=True)
    out = {w: join_senses(sorted(groups[w].values())) for w in sorted(groups)}
    with open(os.path.join(ROOT, "data", "definitions.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=0)
    missing = sorted(need - set(out))
    print(f"저장: {len(out)}개 (뜻풀이 없음 {len(missing)}개: {missing[:10]})")


if __name__ == "__main__":
    main()
