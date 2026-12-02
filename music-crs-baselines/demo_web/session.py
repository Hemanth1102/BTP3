"""In-memory turns and TalkPlayData conversation export."""

import math
from dataclasses import dataclass, field
from threading import Lock
from typing import Optional

from recommender_v2.training.turns import get_turn_context

from .replay import Replay


TOP_K = 20


class SessionConflict(ValueError):
    pass


def gold_metrics(track_ids, track_id):
    rank = track_ids.index(track_id) + 1 if track_id in track_ids else None
    in_top20 = rank is not None and rank <= TOP_K
    return {"rank": rank, "in_top20": in_top20, "in_pool": rank is not None,
            "ndcg_at_20": 1 / math.log2(rank + 1) if in_top20 else 0.0}


@dataclass
class Ranking:
    track_ids: list
    top20: list
    sources: dict
    reply: Optional[str]
    planner_state: Optional[dict]
    timings: dict
    response_notice: Optional[str] = None
    orderings: dict = field(default_factory=dict)
    retriever_lengths: dict = field(default_factory=dict)

    def as_dict(self):
        return {
            "top20": self.top20, "reply": self.reply, "planner_state": self.planner_state,
            "pool_size": len(self.track_ids), "timings": self.timings,
            "response_notice": self.response_notice,
        }

    def selection(self, track):
        track_id = track["track_id"]
        return {
            "gold": track, **gold_metrics(self.track_ids, track_id),
            "sources": self.sources.get(track_id, []),
            "comparisons": {name: gold_metrics(ids, track_id) for name, ids in self.orderings.items()},
        }

    def trace(self, selection):
        state = self.planner_state or {}
        hits = {source["retriever"]: source["rank"] for source in selection["sources"]} if selection else {}
        return {
            "intent": state.get("intent"), "artists": state.get("artist_names", []), "albums": state.get("album_names", []),
            "pool_size": len(self.track_ids), "timings": self.timings,
            "retrievers": [{"name": name, "length": length, "gold_rank": hits.get(name),
                            "found_gold": name in hits if selection else None}
                           for name, length in self.retriever_lengths.items()],
        }


@dataclass
class Turn:
    number: int
    message: str
    fast_mode: bool
    progress: Optional[str] = "queued"
    ranking: Optional[Ranking] = None
    selection: Optional[dict] = None

    def transcript(self):
        messages = [{"role": "user", "content": self.message, "turn_number": self.number}]
        if self.selection is not None or (self.ranking and self.ranking.reply):
            messages.append({"role": "assistant", "content": self.ranking.reply or "", "turn_number": self.number})
        if self.selection is not None:
            messages.append({"role": "music", "content": self.selection["gold"]["track_id"], "turn_number": self.number})
        return messages

    def details(self):
        return {
            "turn_number": self.number, "message": self.message, "fast_mode": self.fast_mode,
            "progress": self.progress, "selection": self.selection,
            **({**self.ranking.as_dict(), "trace": self.ranking.trace(self.selection)} if self.ranking else {}),
        }

    def metrics(self, *, export=False):
        metrics = {"turn_number": self.number, "message": self.message, "fast_mode": self.fast_mode, **self.selection}
        if not export:
            metrics["trace"] = self.ranking.trace(self.selection)
        return metrics


@dataclass
class Session:
    session_id: str
    user_id: Optional[str] = None
    completed: list = field(default_factory=list)
    pending: Optional[Turn] = None
    lock: Lock = field(default_factory=Lock, repr=False)
    replay: Optional[Replay] = None

    def start(self, message, fast_mode):
        if self.pending is not None:
            raise SessionConflict("Finish the current turn and pick its gold track first.")
        number = len(self.completed) + 1
        if self.replay is not None:
            if number > self.replay.turn_count:
                raise SessionConflict("This dev session has finished.")
            # Preserve the original earlier messages, as offline inference does.
            context = self.replay.context(number)
            turn = Turn(number, context.latest_user_message, fast_mode)
        else:
            turn = Turn(number, message, fast_mode)
            context = get_turn_context(self.transcript() + turn.transcript(), number, require_ground_truth=False)
        self.pending = turn
        return turn, context

    def select(self, track):
        if self.pending is None or self.pending.ranking is None:
            raise SessionConflict("Run a turn before picking a gold track.")
        turn = self.pending
        turn.selection = turn.ranking.selection(track)
        self.completed.append(turn)
        self.pending = None
        return turn.selection

    def undo(self):
        if self.pending is not None:
            self.pending = None
        elif self.completed:
            self.completed.pop()

    def transcript(self):
        return [message for turn in self.completed for message in turn.transcript()]

    def snapshot(self, *, export=False):
        metrics = [turn.metrics(export=export) for turn in self.completed]
        count = len(metrics)
        result = {
            "session_id": self.session_id, "user_id": self.user_id,
            "conversations": self.transcript(), "turns": metrics,
            "mean_ndcg_at_20": sum(turn["ndcg_at_20"] for turn in metrics) / count if count else 0.0,
            "pool_hit_rate": sum(turn["in_pool"] for turn in metrics) / count if count else 0.0,
        }
        if self.replay is not None:
            result["replay"] = self.replay.as_dict()
        if not export:
            active = self.pending or (self.completed[-1] if self.completed else None)
            if self.pending is not None:
                result["conversations"].extend(self.pending.transcript())
            result.update({"pending": self.pending is not None, "active_turn": active.details() if active else None})
        return result
