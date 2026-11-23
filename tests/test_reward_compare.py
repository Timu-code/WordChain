from baselines import GreedyMin, RandomPolicy
from reward_compare import bias_metrics

TOY = ["가방", "방학", "학교", "교사", "사과", "과일", "일기", "기차", "차표", "표범",
       "범인", "인사", "사자", "자동", "동기", "기억", "억지", "지도", "도서", "서리"]


def test_bias_metrics_ranges_and_greedy_follows_greedy():
    r = bias_metrics(RandomPolicy(0), TOY, pos_games=10, node_limit=2_000_000)
    assert r["n_pos"] > 0
    assert 0.0 <= r["greedy_agree"] <= 1.0
    # Greedy-Min 자신은 항상 자기 수를 따른다 -> 탐욕 일치율 1
    g = bias_metrics(GreedyMin(0), TOY, pos_games=10, node_limit=2_000_000)
    assert g["greedy_agree"] == 1.0
