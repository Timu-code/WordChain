from baselines import GreedyMin, RandomPolicy
from analyze_v2 import position_metrics, vocab_structure

TOY = ["가방", "방학", "학교", "교사", "사과", "과일", "일기", "기차", "차표", "표범",
       "범인", "인사", "사자", "자동", "동기", "기억", "억지", "지도", "도서", "서리"]


def test_position_metrics_ranges_and_greedy_agrees_with_itself():
    r = position_metrics(RandomPolicy(0), TOY, pos_games=10)
    assert r["n_pos"] > 0 and 0.0 <= r["greedy_agree"] <= 1.0
    assert r["opp_min"] <= r["opp_chosen"] or r["opp_chosen"] >= 0
    g = position_metrics(GreedyMin(0), TOY, pos_games=10)
    assert g["greedy_agree"] == 1.0 and g["opp_chosen"] == g["opp_min"]


def test_vocab_structure_dueum_reduces_dead_ends():
    s0, s1 = vocab_structure(["가리", "이모", "모자", "자리"], False), vocab_structure(["가리", "이모", "모자", "자리"], True)
    assert s1["dead"] <= s0["dead"]
