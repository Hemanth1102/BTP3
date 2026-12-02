"""Offline checks for replay, ranker comparisons and LightGBM contributions."""

import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import lightgbm as lgb
import numpy as np

from demo_web.app import load_comparison_rankers
from demo_web.explanations import track_explanations
from demo_web.replay import load_dev_sessions
from recommender_v2.features import FeatureBuilder
from recommender_v2.ranker import LightGBMRanker
from recommender_v2.splits import DEV_SPLIT
from recommender_v2.training.build_dataset import DATASET_NAME
from recommender_v2.training.turns import get_turn_context
from run_blind_inference import predict_rows
from test_demo_web import OUTSIDE, TRACKS, setup
from test_training_pipeline import check


def train_fixture(path, features):
    X = np.random.RandomState(21).normal(size=(128, len(features)))
    labels = np.zeros(128, dtype=np.int8)
    labels[np.arange(32) * 4 + X[:, 0].reshape(-1, 4).argmax(axis=1)] = 1
    dataset = lgb.Dataset(X, label=labels, group=[4] * 32, feature_name=features)
    params = {"objective": "lambdarank", "min_data_in_leaf": 2, "verbosity": -1, "num_threads": 2}
    lgb.train(params, dataset, num_boost_round=5).save_model(str(path))
    return X


def check_rankers():
    names = ["cooc_track_score", "artist_streak_last", "rrf_sum_z"]
    expected = FeatureBuilder().feature_names()
    with TemporaryDirectory() as temp:
        good = Path(temp) / "old.txt"
        X = train_fixture(good, names)
        ranker = load_comparison_rankers([good], expected)["old"]
        X = X[:20].copy()
        X[0, 1] = np.nan
        features = [dict(zip(names, row)) for row in X]
        features[0][names[1]] = None
        contributions = ranker.predict_contributions(features)
        raw = ranker.model.predict(X, raw_score=True)
        np.testing.assert_allclose(contributions[:, :-1].sum(axis=1) + contributions[:, -1], raw, atol=1e-12)
        np.testing.assert_allclose(ranker.predict(features), raw, atol=1e-12)
        check(contributions.shape == (20, len(names) + 1), "saved subset ranker contributions plus bias equal raw scores")

        bad = Path(temp) / "bad.txt"
        train_fixture(bad, ["unsupported_feature"])
        for load in (lambda: load_comparison_rankers([bad], expected),
                     lambda: LightGBMRanker(str(bad), expected_features=expected)):
            try:
                load()
            except ValueError as exc:
                check("unsupported_feature" in str(exc), "unsupported ranker feature is rejected at startup")
            else:
                check(False, "unsupported ranker feature is rejected at startup")

    mock_ranker = SimpleNamespace(
        feature_names=["cooc_track_score", "ignored", "artist_streak_last", "unmapped_name", "album_match"],
        predict_contributions=Mock(return_value=[[0.6, -2, 0.3, 0.8, 0.1, 200]]),
    )
    row = {"track_id": "test"}
    reasons = track_explanations(mock_ranker, [row, {"track_id": "other"}], ["test"])["test"]
    mock_ranker.predict_contributions.assert_called_once_with([row])
    check([reason["label"] for reason in reasons] == ["unmapped_name", "often played together", "same artist streak"],
          "chips keep the three largest positive feature contributions, excluding bias")


def check_replay():
    conversation = [
        {"role": role, "content": content, "turn_number": turn}
        for turn, gold in enumerate([TRACKS[29], OUTSIDE, TRACKS[2]], 1)
        for role, content in [("user", f"Recorded request {turn}"), ("music", gold),
                              ("assistant", f"Original assistant {turn}")]
    ]
    row = {"session_id": "dev-source", "user_id": "recorded-user", "conversations": conversation}
    loader = Mock(return_value={0: row, 199: row})
    old = SimpleNamespace(predict=Mock(side_effect=lambda rows: [abs(28 - int(item["track_id"][-2:])) for item in rows]))
    client, recommender, generator = setup(replay_loader=loader, comparison_rankers={"v5": old})
    make_features = recommender.feature_builder.build_candidate_features.side_effect

    def pool_features(*args, **kwargs):
        features = make_features(*args, **kwargs)
        for candidate in features:
            candidate["rrf_sum"] = -int(candidate["track_id"][-2:])
        return features

    recommender.feature_builder.build_candidate_features.side_effect = pool_features
    check(client.get("/api/replay/sessions").json() == list(range(200)), "picker exposes exactly dev sessions 0–199")
    for index in (200, 399):
        check(client.post("/api/replay", json={"index": index}).status_code == 403,
              f"sealed session {index} is rejected")
    for index in (-1, 400, 999):
        check(client.post("/api/replay", json={"index": index}).status_code == 422,
              f"out-of-range session {index} is rejected")
    loader.assert_not_called()
    check(client.post("/api/replay", json={"index": 199}).status_code == 200, "last allowed replay session can start")
    created = client.post("/api/replay", json={"index": 0}).json()
    loader.assert_called_once_with()
    url = f"/api/session/{created['session_id']}"
    check(client.post("/api/turn", json={**created, "message": "Manual input"}).status_code == 409,
          "recorded turns cannot be replaced by live input")

    for t in range(1, 4):
        context = get_turn_context(conversation, t)
        response = client.post("/api/replay/next", json=created)
        check(response.status_code == 200, f"replay turn {t} completes")
        result = response.json()
        inputs = recommender.retrieve_for_ranking.call_args.kwargs
        check(inputs["conversation_history"] == context.history and inputs["anchor_track_ids"] == context.anchor_track_ids
              and inputs["user_id"] == row["user_id"] and context.history[-1]["role"] == "user",
              f"replay turn {t} sees exactly the offline history, user, and anchors")
        check(generator.generate.call_args.args[:3] == (f"dev-source:{t}", context.history, t)
              and result["selection"]["gold"]["track_id"] == context.ground_truth,
              f"replay turn {t} generates from visible inputs and automatically records the real gold")

    session = client.get(url).json()
    rows = [{**row, "conversations": get_turn_context(conversation, turn).history} for turn in range(1, 4)]
    offline = predict_rows(rows, recommender, log=lambda _: None)
    gains = []
    for prediction in offline:
        context = get_turn_context(conversation, prediction["turn_number"])
        ranked = prediction["predicted_track_ids"]
        gains.append(1 / math.log2(ranked.index(context.ground_truth) + 2) if context.ground_truth in ranked else 0.0)
    check(session["mean_ndcg_at_20"] == sum(gains) / len(gains) and not session["pending"],
          "completed replay mean nDCG equals independent offline scoring")

    first = session["turns"][0]
    comparisons = first["comparisons"]
    check({key: value["rank"] for key, value in comparisons.items()} == {"v6": 2, "RRF": 30, "v5": 29}
          and comparisons["RRF"]["ndcg_at_20"] == comparisons["v5"]["ndcg_at_20"] == 0.0
          and all(item["rank"] is None for item in session["turns"][1]["comparisons"].values()),
          "each ranker scores the same pool, including deep ranks and misses")
    check(first["trace"]["retrievers"] == [
        {"name": "bm25_stub", "length": 30, "gold_rank": 30, "found_gold": True},
        {"name": "dense_stub", "length": 15, "gold_rank": 15, "found_gold": True},
    ] and first["trace"]["intent"] == "discovery" and first["trace"]["pool_size"] == 30
          and all(not entry["found_gold"] for entry in session["turns"][1]["trace"]["retrievers"]),
          "trace exposes per-retriever lengths and gold hits after selection")
    check(client.post("/api/replay/next", json=created).status_code == 409, "completed replay cannot advance past its last turn")
    client.post("/api/undo", json=created)
    check(client.post("/api/replay/next", json={**created, "fast_mode": True}).json()["turn_number"] == 3,
          "undo lets the replay repeat a turn in fast mode")

    with patch("datasets.load_dataset") as load:
        load_dev_sessions()
        load.assert_called_once_with(DATASET_NAME, split=f"{DEV_SPLIT}[0:200]")
    print("Replay loader requests only the allowed dev prefix.")


if __name__ == "__main__":
    check_rankers()
    check_replay()
    print("All demo v2 tests passed.")
