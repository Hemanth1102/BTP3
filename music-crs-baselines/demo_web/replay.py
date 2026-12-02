"""Replay from the allowed dev prefix using the offline visibility rules."""

from dataclasses import dataclass

from recommender_v2.splits import DEV_SPLIT, DEV_TRAIN
from recommender_v2.training.turns import get_turn_context


REPLAY_SESSIONS = DEV_TRAIN[0]


def load_dev_sessions():
    from datasets import load_dataset
    from recommender_v2.training.build_dataset import DATASET_NAME

    return load_dataset(DATASET_NAME, split=f"{DEV_SPLIT}[{REPLAY_SESSIONS.start}:{REPLAY_SESSIONS.stop}]")


@dataclass
class Replay:
    index: int
    source_id: str
    conversations: list

    @property
    def turn_count(self):
        return sum(message["role"] == "user" for message in self.conversations)

    def context(self, turn):
        return get_turn_context(self.conversations, turn, require_ground_truth=False)

    def gold(self, turn):
        return get_turn_context(self.conversations, turn).ground_truth

    def as_dict(self):
        return {"index": self.index, "source_id": self.source_id, "turn_count": self.turn_count}
