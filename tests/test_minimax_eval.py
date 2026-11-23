from baselines import RandomPolicy
from eval_minimax import evaluate_policy

TOY = ["가방", "방학", "학교", "교사", "사과", "과일", "일기", "기차", "차표", "표범",
       "범인", "인사", "사자", "자동", "동기", "기억", "억지", "지도", "도서", "서리"]


def test_evaluate_policy_returns_valid_metrics():
    r = evaluate_policy(RandomPolicy(0), TOY, games=10, pos_games=10, node_limit=2_000_000)
    assert 0.0 <= r["win_rate"] <= 1.0
    assert 0.0 <= r["first"] <= 1.0 and 0.0 <= r["second"] <= 1.0
    assert 0.0 <= r["hit"] <= 1.0
    assert r["n_pos"] > 0
