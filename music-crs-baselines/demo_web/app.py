"""Serve the local demo with the same ranking pipeline as blind inference."""

import argparse
import logging
import time
from collections import defaultdict
from pathlib import Path
from threading import Lock
from typing import Optional
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from recommender_v2.planner import QueryState
from recommender_v2.ranker import LightGBMRanker, RRFRanker
from recommender_v2.splits import FINAL_HOLDOUT
from recommender_v2.training.turns import session_query_id

from .explanations import track_explanations
from .replay import REPLAY_SESSIONS, Replay, load_dev_sessions
from .search import CatalogueSearch
from .session import TOP_K, Ranking, Session, SessionConflict


LOGGER = logging.getLogger(__name__)
INDEX = Path(__file__).with_name("static") / "index.html"
NO_GENERATOR = "(response generator not available)"


class NewSession(BaseModel):
    user_id: Optional[str] = None


class SessionRequest(BaseModel):
    session_id: str


class TurnRequest(SessionRequest):
    message: str
    fast_mode: bool = False


class SelectionRequest(SessionRequest):
    track_id: str


class ReplayRequest(BaseModel):
    index: int


class ReplayTurnRequest(SessionRequest):
    fast_mode: bool = False


def rank_turn(recommender, catalogue, generator, response_notice, session, turn, context, progress,
              primary_name, comparison_rankers):
    timings = dict.fromkeys(("planner", "retrieval", "features", "ranking", "reply"), 0.0)
    query_inputs = {
        "query": context.latest_user_message,
        "conversation_history": context.history,
        "anchor_track_ids": context.anchor_track_ids,
    }
    if turn.fast_mode:
        state = QueryState(raw_query=context.latest_user_message, anchor_track_ids=list(context.anchor_track_ids))
    else:
        progress("planner")
        started = time.perf_counter()
        state = recommender.plan(**query_inputs)
        timings["planner"] = time.perf_counter() - started

    progress("retrieval")
    started = time.perf_counter()
    state, results = recommender.retrieve_for_ranking(**query_inputs, user_id=session.user_id, state=state)
    timings["retrieval"] = time.perf_counter() - started

    progress("features")
    started = time.perf_counter()
    features = recommender.build_features(
        results, user_id=session.user_id, anchor_track_ids=context.anchor_track_ids,
        query_state=state, turn_index=turn.number,
    )
    timings["features"] = time.perf_counter() - started

    progress("ranking")
    started = time.perf_counter()
    track_ids = recommender.rank_candidates(features)
    orderings = {primary_name: track_ids}
    orderings.update({name: recommender.rank_candidates(features, ranker=ranker)
                      for name, ranker in comparison_rankers.items()})
    explanations = {}
    if isinstance(recommender.ranker, LightGBMRanker):
        explanations = track_explanations(recommender.ranker, features, track_ids[:TOP_K])
    timings["ranking"] = time.perf_counter() - started

    sources = defaultdict(list)
    for name, candidates in results.items():
        for candidate in candidates:
            sources[candidate.track_id].append({"retriever": name, "rank": int(candidate.rank)})
    top20 = [
        {**catalogue.describe(track_id), "rank": rank, "sources": sources.get(track_id, []),
         "explanations": explanations.get(track_id, [])}
        for rank, track_id in enumerate(track_ids[:TOP_K], 1)
    ]
    reply = None
    if generator is not None and top20:
        progress("reply")
        started = time.perf_counter()
        source_id = session.replay.source_id if session.replay else session.session_id
        reply = generator.generate(session_query_id(source_id, turn.number), context.history, turn.number,
                                   track_ids[:TOP_K]).text or None
        timings["reply"] = time.perf_counter() - started

    return Ranking(track_ids, top20, dict(sources), reply, None if turn.fast_mode else state.to_dict(),
                   timings, response_notice, orderings, {name: len(items) for name, items in results.items()})


def create_app(recommender, catalogue, generator=None, response_notice=None, *, primary_name="v6",
               comparison_rankers=None, replay_loader=load_dev_sessions):
    app = FastAPI(title="Music CRS local demo")
    sessions = {}
    sessions_lock = Lock()
    model_lock = Lock()
    replay_rows = None
    replay_lock = Lock()
    comparison_rankers = {"RRF": RRFRanker(), **(comparison_rankers or {})}

    def add_session(user_id, *, replay=None):
        session = Session(uuid4().hex, user_id or None, replay=replay)
        with sessions_lock:
            sessions[session.session_id] = session
        return {"session_id": session.session_id}

    def get_session(session_id):
        with sessions_lock:
            session = sessions.get(session_id)
        if session is None:
            raise HTTPException(404, "Session expired or unknown. Start a new session.")
        return session

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(INDEX)

    @app.post("/api/session")
    def new_session(request: Optional[NewSession] = None):
        return add_session(request.user_id if request else None)

    @app.get("/api/replay/sessions")
    def replay_sessions():
        return list(REPLAY_SESSIONS)

    @app.post("/api/replay")
    def new_replay(request: ReplayRequest):
        nonlocal replay_rows
        if request.index in FINAL_HOLDOUT:
            raise HTTPException(403, "That dev session is in the sealed holdout.")
        if request.index not in REPLAY_SESSIONS:
            raise HTTPException(422, "Choose a dev session between 0 and 199.")
        with replay_lock:
            if replay_rows is None:
                try:
                    replay_rows = replay_loader()
                except Exception as exc:
                    LOGGER.exception("Could not load replay sessions")
                    raise HTTPException(503, "Could not load dev sessions for replay.") from exc
            row = replay_rows[request.index]
        replay = Replay(request.index, row["session_id"], row["conversations"])
        return add_session(row.get("user_id"), replay=replay)

    @app.post("/api/turn")
    def run_turn(request: TurnRequest):
        session = get_session(request.session_id)
        if session.replay is not None:
            raise HTTPException(409, "Use the next replay turn for this session.")
        message = request.message.strip()
        if not message:
            raise HTTPException(422, "Enter a message first.")
        return execute_turn(session, message, request.fast_mode)

    @app.post("/api/replay/next")
    def next_replay_turn(request: ReplayTurnRequest):
        session = get_session(request.session_id)
        if session.replay is None:
            raise HTTPException(409, "This session is not a replay.")
        return execute_turn(session, None, request.fast_mode)

    def execute_turn(session, message, fast_mode):
        with session.lock:
            try:
                turn, context = session.start(message, fast_mode)
            except SessionConflict as exc:
                raise HTTPException(409, str(exc)) from exc

        def progress(stage):
            with session.lock:
                if session.pending is turn:
                    turn.progress = stage

        try:
            with model_lock:
                with session.lock:
                    if session.pending is not turn:
                        raise HTTPException(409, "This turn was undone.")
                ranking = rank_turn(recommender, catalogue, generator, response_notice, session, turn, context, progress,
                                    primary_name, comparison_rankers)
            with session.lock:
                if session.pending is not turn:
                    raise HTTPException(409, "This turn was undone.")
                turn.ranking = ranking
                turn.progress = None
                if session.replay is not None:
                    session.select(catalogue.describe(session.replay.gold(turn.number)))
                return turn.details()
        except Exception as exc:
            with session.lock:
                if session.pending is turn:
                    session.pending = None
            if isinstance(exc, HTTPException):
                raise
            if isinstance(exc, ConnectionError):
                LOGGER.warning("Ollama connection failed: %s", exc)
                raise HTTPException(503, "Ollama not running or unreachable. Start it with `ollama serve` and try again.") from exc
            LOGGER.exception("Demo turn failed")
            raise HTTPException(500, f"Could not finish this turn. {exc}") from exc

    @app.get("/api/search")
    def search(q: str = "", limit: int = Query(30, ge=1)):
        return catalogue.search(q, limit)

    @app.post("/api/select")
    def select(request: SelectionRequest):
        session = get_session(request.session_id)
        track = catalogue.tracks.get(request.track_id)
        if track is None:
            raise HTTPException(404, "Track not found in the catalogue.")
        with session.lock:
            try:
                return session.select(track)
            except SessionConflict as exc:
                raise HTTPException(409, str(exc)) from exc

    @app.post("/api/undo")
    def undo(request: SessionRequest):
        session = get_session(request.session_id)
        with session.lock:
            session.undo()
            return session.snapshot()

    @app.get("/api/session/{session_id}")
    def inspect_session(session_id: str):
        session = get_session(session_id)
        with session.lock:
            return session.snapshot()

    @app.get("/api/session/{session_id}/export")
    def export(session_id: str):
        session = get_session(session_id)
        with session.lock:
            return JSONResponse(session.snapshot(export=True), headers={
                "Content-Disposition": f'attachment; filename="talkplay-{session_id}.json"',
            })

    return app


def ranker_name(path):
    return (path.parent.name or path.stem) if path.stem == "ranker" else path.stem


def load_comparison_rankers(paths, expected_features):
    return {ranker_name(path): LightGBMRanker(str(path), expected_features=expected_features) for path in paths}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranker", default=Path("models/v6/ranker.txt"), type=Path)
    parser.add_argument("--compare-rankers", nargs="+", default=[], type=Path)
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--planner-model", default="qwen3:8b")
    responses = parser.add_mutually_exclusive_group()
    responses.add_argument("--responses", action="store_true")
    responses.add_argument("--no-responses", action="store_false", dest="responses")
    parser.set_defaults(responses=False)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    for path in [args.ranker, *args.compare_rankers]:
        if not path.is_file():
            parser.error(f"No LightGBM model found at {path}.")
    names = ["RRF", *(ranker_name(path) for path in [args.ranker, *args.compare_rankers])]
    if len(set(name.casefold() for name in names)) != len(names):
        parser.error("Ranker names must be distinct from one another and from RRF.")
    schema = args.ranker.with_name("ranker_features.json")
    if not schema.is_file():
        parser.error(f"The ranker requires its feature manifest at {schema}.")

    started = time.perf_counter()
    from recommender_v2.training.metadata import load_track_metadata
    from run_blind_inference import build_recommender

    metadata = load_track_metadata()
    try:
        recommender = build_recommender(
            args.ranker, metadata, models=args.models, device=args.device, planner_model=args.planner_model,
        )
        compare = load_comparison_rankers(args.compare_rankers, recommender.feature_builder.feature_names())
    except ValueError as exc:
        parser.error(str(exc))
    catalogue = CatalogueSearch(metadata)
    generator = None
    response_notice = None
    if args.responses:
        try:
            from recommender_v2.response.generator import ResponseGenerator
        except ImportError as exc:
            response_notice = NO_GENERATOR
            LOGGER.warning("%s %s", response_notice, exc)
        else:
            generator = ResponseGenerator(metadata, model=args.planner_model)

    print(f"Demo loaded {len(catalogue.tracks):,} tracks and {len(recommender.retrievers)} retrievers "
          f"in {time.perf_counter() - started:.2f} s.", flush=True)

    import uvicorn

    app = create_app(recommender, catalogue, generator, response_notice,
                     primary_name=ranker_name(args.ranker), comparison_rankers=compare)
    uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
