"""Schema and bounded reads for the candidate feature files."""

import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq


IDS = ("query_id", "session_id", "user_id", "track_id")
META_COLUMNS = (*IDS, "turn_number", "label", "query_has_positive")
ROW_COLUMNS = ("query_id", "session_id", "turn_number", "label", "query_has_positive")
CHUNK_ROWS = 32_768
# Counts such as same_artist_as_anchor and fractional overlap features stay floats.
FLAGS = {
    "has_query_retrieval", "has_personalized_retrieval", "has_item_to_item", "has_entity_lookup",
    "is_anchor", "seen_in_session", "has_user", "need_new_artist", "need_new_track",
    "need_personalization", "has_year_constraint", "artist_match", "album_match", "title_match",
    "rejected_artist_match", "year_in_range", "same_artist_as_last_anchor", "same_album_as_last_anchor",
    "last_anchors_same_album", "last_anchors_same_artist",
}


def metadata_path(path):
    return Path(f"{path}.meta.json")


class FeatureFile:
    def __init__(self, path):
        self.path = Path(path)
        self.parquet = self.path.suffix.lower() == ".parquet"
        if self.parquet:
            self.columns = pq.ParquetFile(self.path).schema_arrow.names
        elif self.path.suffix.lower() == ".csv":
            self.columns = list(pd.read_csv(self.path, nrows=0).columns)
        else:
            raise ValueError(f"Expected a CSV or Parquet feature file, got {self.path}.")

        meta = metadata_path(self.path)
        if meta.is_file():
            self.features = json.loads(meta.read_text(encoding="utf-8"))["feature_names"]
            self.require(self.features)
        else:
            self.features = [name for name in self.columns if name not in META_COLUMNS]
            print(f"No {meta.name}; inferring {len(self.features)} features.")

    def require(self, columns):
        missing = [name for name in columns if name not in self.columns]
        if missing:
            raise ValueError(f"{self.path} is missing columns: {missing[:5]}")

    def csv_options(self, columns, *, compact_flags=False):
        dtypes = {name: "float32" for name in columns if name in self.features}
        for name in columns:
            if name in IDS:
                dtypes[name] = "string"
            elif name in {"label", "query_has_positive"}:
                dtypes[name] = "int8"
            elif name == "turn_number":
                dtypes[name] = "int32"
            elif compact_flags and (name in FLAGS or name.startswith("intent_") or name.endswith("_present")):
                dtypes[name] = "Int8"  # keeps missing feature flags as nulls in Parquet
        return {
            "usecols": columns, "dtype": dtypes, "keep_default_na": False,
            "na_values": {name: [""] if name in IDS else ["", "nan", "NaN", "NA", "null", "None"]
                          for name in columns},
        }

    def batches(self, columns, *, chunksize=CHUNK_ROWS, compact_flags=False):
        if self.parquet:
            with pq.ParquetFile(self.path) as reader:
                for batch in reader.iter_batches(columns=columns, batch_size=chunksize, use_threads=False):
                    yield batch.to_pandas()
        else:
            with pd.read_csv(self.path, chunksize=chunksize, **self.csv_options(columns, compact_flags=compact_flags)) as reader:
                yield from reader

    def read(self, columns):
        self.require(columns)
        if self.parquet:
            with pq.ParquetFile(self.path) as reader:
                return reader.read(columns=columns, use_threads=False).to_pandas()
        return pd.read_csv(self.path, **self.csv_options(columns))
