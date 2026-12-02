"""Offline tests for the local demo, using stubbed models and catalogue data."""

import math
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

from fastapi.testclient import TestClient

from demo_web.app import NO_GENERATOR, create_app
from demo_web.search import CatalogueSearch
from recommender_v2.pipeline import RecommenderV2
from recommender_v2.planner import QueryState
from recommender_v2.retrievers.base import RetrievalResult
from recommender_v2.training.turns import get_turn_context
from run_blind_inference import predict_rows
from test_training_pipeline import check


TRACKS = [f"track-{index:02}" for index in range(30)]
OUTSIDE = "catalogue-only"


def metadata(title, artist="Test Artist", album="Test Album", popularity=0):
    return {"track_name": title, "artist_names": [artist], "album_names": [album],
            "year": 2000, "genres": ["rock", "pop", "indie", "extra tag"], "popularity": popularity}


def setup(with_generator=True, **app_options):
    catalogue = CatalogueSearch({track: metadata(f"Song {track[-2:]}") for track in [*TRACKS, OUTSIDE]})

    def retrieve(name, tracks, **inputs):
        return [RetrievalResult(track, 1.0, rank, name) for rank, track in enumerate(tracks, 1)
                if track not in inputs["anchor_track_ids"]]

    retrievers = []
    for name, tracks in [("bm25_stub", TRACKS), ("dense_stub", TRACKS[1::2])]:
        retrievers.append(SimpleNamespace(name=name, retrieve=Mock(side_effect=lambda name=name, tracks=tracks, **kw:
                                                                   retrieve(name, tracks, **kw))))

    def features(retrieval_results, **_):
        track_ids = dict.fromkeys(item.track_id for items in retrieval_results.values() for item in items)
        # Ties are intentional to cover the production sort's candidate-order tie-break.
        return [{"track_id": track_id, "score": int(track_id[-2:]) // 2} for track_id in track_ids]

    planner = Mock()
    planner.plan.side_effect = lambda query, **_: QueryState(raw_query=query, bm25_query=query, semantic_query=query)
    feature_builder = SimpleNamespace(attach_embeddings=Mock(), build_candidate_features=Mock(side_effect=features))
    ranker = SimpleNamespace(predict=Mock(side_effect=lambda rows: [row["score"] for row in rows]))
    recommender = RecommenderV2(retrievers, planner=planner, ranker=ranker, feature_builder=feature_builder)
    recommender.retrieve_for_ranking = Mock(wraps=recommender.retrieve_for_ranking)
    generator = SimpleNamespace(generate=Mock(return_value=SimpleNamespace(text="Try an indie track.")))
    client = TestClient(create_app(recommender, catalogue, generator if with_generator else None,
                                   response_notice=None if with_generator else NO_GENERATOR, **app_options))
    return client, recommender, generator


def new_session(client, user_id=None):
    return client.post("/api/session", json={"user_id": user_id}).json()["session_id"]


def turn(client, session_id, message, fast=False):
    return client.post("/api/turn", json={"session_id": session_id, "message": message, "fast_mode": fast})


def select(client, session_id, track_id):
    return client.post("/api/select", json={"session_id": session_id, "track_id": track_id})


def check_flow_and_export():
    client, recommender, generator = setup()
    session_id = new_session(client, "demo-user")
    url = f"/api/session/{session_id}"
    started = turn(client, session_id, "First request")
    first = started.json()
    check(started.status_code == 200 and len(first["top20"]) == 20 and first["pool_size"] == 30
          and first["reply"] == "Try an indie track." and first["planner_state"]["raw_query"] == "First request"
          and set(first["timings"]) == {"planner", "retrieval", "features", "ranking", "reply"},
          "normal turn returns 20 tracks, full pool size, reply, planner state and stages")

    visible = [{"role": "user", "content": "First request", "turn_number": 1}]
    inputs = recommender.retrieve_for_ranking.call_args.kwargs
    check(inputs["conversation_history"] == visible and inputs["anchor_track_ids"] == []
          and generator.generate.call_args.args[1] == visible,
          "the current turn reaches retrieval and response generation with only its user message")
    expected = recommender.recommend("First request", "demo-user", visible, [], turn_index=1)
    check([row["track_id"] for row in first["top20"]] == expected,
          "the full pool's first 20 match recommend(), including score ties")
    check(turn(client, session_id, "Blocked request").status_code == 409,
          "a pending gold blocks a new turn")

    gold = first["top20"][1]
    selected = select(client, session_id, gold["track_id"]).json()
    check(selected["rank"] == 2 and selected["in_top20"] and selected["in_pool"]
          and math.isclose(selected["ndcg_at_20"], 1 / math.log2(3))
          and selected["sources"] == gold["sources"] and len(gold["sources"]) == 2 and len(gold["tags"]) == 3,
          "a top-20 gold returns its full rank, nDCG@20, and both sources with ranks")

    check(turn(client, session_id, "Second request").status_code == 200, "the next turn starts after the gold pick")
    inputs = recommender.retrieve_for_ranking.call_args.kwargs
    check(inputs["anchor_track_ids"] == [gold["track_id"]] and inputs["user_id"] == "demo-user"
          and [row["role"] for row in inputs["conversation_history"]] == ["user", "assistant", "music", "user"]
          and inputs["conversation_history"][-1]["content"] == "Second request"
          and recommender.feature_builder.build_candidate_features.call_args.kwargs["turn_index"] == 2,
          "the earlier gold becomes an anchor and history ends at the new user message")

    deep_pick = select(client, session_id, TRACKS[2]).json()
    check(deep_pick["in_pool"] and not deep_pick["in_top20"] and deep_pick["rank"] > 20
          and deep_pick["ndcg_at_20"] == 0 and deep_pick["sources"],
          "a retrieved gold outside the top 20 keeps its full-pool rank and source")
    check(turn(client, session_id, "Third request").status_code == 200, "third turn starts")
    outside = client.get("/api/search", params={"q": "Song ly"}).json()[0]
    miss = select(client, session_id, outside["track_id"]).json()
    check(not miss["in_pool"] and not miss["in_top20"] and miss["rank"] is None
          and miss["ndcg_at_20"] == 0 and miss["sources"] == [],
          "a catalogue-only gold records a pool miss and zero nDCG@20")

    export = client.get(f"{url}/export")
    record = export.json()
    check(export.headers["content-disposition"].startswith("attachment;")
          and record["session_id"] == session_id and record["user_id"] == "demo-user"
          and [(row["turn_number"], row["role"]) for row in record["conversations"]]
          == [(index, role) for index in range(1, 4) for role in ("user", "assistant", "music")]
          and all(set(row) == {"role", "content", "turn_number"} for row in record["conversations"]),
          "export is a TalkPlayData session with complete user, assistant, music turns")
    rows = []
    contexts = []
    for index in range(1, 4):
        context = get_turn_context(record["conversations"], index)
        contexts.append(context)
        rows.append({**record, "conversations": context.history})
    predictions = predict_rows(rows, recommender, log=lambda _: None)
    replay = []
    for prediction, context in zip(predictions, contexts):
        ids = prediction["predicted_track_ids"]
        replay.append(1 / math.log2(ids.index(context.ground_truth) + 2) if context.ground_truth in ids else 0)
    check(replay == [row["ndcg_at_20"] for row in record["turns"]]
          and math.isclose(record["mean_ndcg_at_20"], sum(replay) / 3)
          and math.isclose(record["pool_hit_rate"], 2 / 3),
          "offline re-scoring of the export reproduces nDCG@20 and the session totals are correct")


def check_fast_undo_and_errors():
    client, recommender, _ = setup(with_generator=False)
    session_id = new_session(client)
    url = f"/api/session/{session_id}"
    first = turn(client, session_id, "Fast request", fast=True).json()
    raw = recommender.retrieve_for_ranking.call_args.kwargs["state"]
    check(first["planner_state"] is None and raw == QueryState(raw_query="Fast request")
          and not recommender.planner.plan.called and first["timings"]["planner"] == 0
          and first["reply"] is None and first["response_notice"] == NO_GENERATOR,
          "fast mode passes the empty QueryState and shows the optional-response notice")
    gold = first["top20"][0]["track_id"]
    select(client, session_id, gold)
    initial = client.get(url).json()
    turn(client, session_id, "Pending request", fast=True)
    check(recommender.retrieve_for_ranking.call_args.kwargs["state"].anchor_track_ids == [gold]
          and len(client.get(f"{url}/export").json()["conversations"]) == 3,
          "fast mode keeps true anchors and exporting while pending includes only completed turns")
    undo_body = {"session_id": session_id}
    undo = client.post("/api/undo", json=undo_body)
    check(undo.json() == initial and initial["turns"][0]["fast_mode"]
          and initial["conversations"][1]["content"] == "",
          "undoing a pending turn restores the previous view and empty assistant content is preserved")
    undone = client.post("/api/undo", json=undo_body).json()
    check(undone["conversations"] == [] and undone["turns"] == [], "undo removes a completed turn and its metrics")
    recommender.planner.plan.side_effect = ConnectionError("stubbed connectivity failure")
    failed = turn(client, session_id, "Failing request")
    check(failed.status_code == 503 and "ollama serve" in failed.json()["detail"]
          and not client.get(url).json()["pending"], "a planner connection failure yields a retryable page error")


def check_model_lock():
    client, recommender, generator = setup()
    entered = Event()
    release = Event()

    def block_reply(*args):
        entered.set()
        assert release.wait(timeout=5)
        return SimpleNamespace(text="Done.")

    generator.generate.side_effect = block_reply
    first, second = new_session(client), new_session(client)
    with ThreadPoolExecutor(max_workers=2) as threads:
        first_turn = threads.submit(turn, client, first, "First")
        second_turn = None
        try:
            assert entered.wait(timeout=5)
            second_turn = threads.submit(turn, client, second, "Second")
            deadline = time.perf_counter() + 4
            while time.perf_counter() < deadline:
                if client.get(f"/api/session/{second}").json()["pending"]:
                    break
            check(client.get(f"/api/session/{first}").json()["active_turn"]["progress"] == "reply"
                  and client.get(f"/api/session/{second}").json()["active_turn"]["progress"] == "queued"
                  and recommender.planner.plan.call_count == 1,
                  "a shared model lock covers response generation and progress remains visible")
        finally:
            release.set()
        assert first_turn.result().status_code == second_turn.result().status_code == 200


def check_search():
    rows = {str(i): metadata(f"Synthetic track {i}", "Singer", "Album", i) for i in range(47066)}
    rows.update({"exact": metadata("Déjà-vu", "Artist", "Record", 5),
                 "exact-popular": metadata("Déjà Vu", "Artist", "Record", 10),
                 "prefix": metadata("Déjà Vu Again", "Artist", "Record", 200000),
                 "partial": metadata("A Little Déjà Vu", "Artist", "Record", 300000),
                 "multi": metadata("Oceán", "Azure Sky", "Summer", 10)})
    search = CatalogueSearch(rows)
    check([row["track_id"] for row in search.search("DÉJÀ — VU")] == ["exact-popular", "exact", "prefix", "partial"],
          "search normalizes accents, case and punctuation, and ranks exact, prefix and partial with popularity ties")
    check(search.search("sky summer ocean")[0]["track_id"] == "multi",
          "search matches tokens across title, artist and album")
    elapsed = []
    for query in ("singer", "synthetic track 47", "sky summer ocean", "rare nonexistent track"):
        started = time.perf_counter()
        search.search(query)
        elapsed.append(time.perf_counter() - started)
    check(len(rows) == 47071 and max(elapsed) < 0.2, f"47,071-track search stays below 200 ms ({max(elapsed) * 1000:.1f} ms max)")


if __name__ == "__main__":
    check_flow_and_export()
    check_fast_undo_and_errors()
    check_model_lock()
    check_search()
    print("All demo web tests passed.")
