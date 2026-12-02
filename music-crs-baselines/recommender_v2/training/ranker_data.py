"""Query groups and shard access for LightGBM's bounded-memory Dataset input."""

from dataclasses import dataclass
from typing import Optional

import lightgbm as lgb
import numpy as np
import pandas as pd

from .feature_files import CHUNK_ROWS, ROW_COLUMNS, FeatureFile


def query_order(query_ids):
    # The usual input is already grouped. Keep the original candidate order
    # within a query even if a file contains interleaved query rows.
    if query_ids.ne(query_ids.shift()).fillna(True).sum() == query_ids.nunique():
        return None
    return query_ids.sort_values(kind="stable").index.to_numpy(dtype=np.int32)


def load_dataset(path, features=None):
    """Read one CSV or Parquet shard, projecting only scoring columns."""
    source = path if isinstance(path, FeatureFile) else FeatureFile(path)
    source.require(ROW_COLUMNS)
    selected = source.features if features is None else features
    extras = [name for name in ("has_user", "rrf_sum") if name in source.columns]
    df = source.read(list(dict.fromkeys([*ROW_COLUMNS, *selected, *extras])))
    order = query_order(df["query_id"])
    if order is not None:
        df = df.take(order).reset_index(drop=True)
    return df, source.features


@dataclass
class RankerShard:
    source: FeatureFile
    queries: pd.DataFrame
    labels: np.ndarray
    order: Optional[np.ndarray]

    @classmethod
    def scan(cls, source):
        rows = source.read(list(ROW_COLUMNS))
        if rows[["query_id", "session_id"]].isna().any().any():
            raise ValueError(f"{source.path} contains a missing query_id or session_id.")
        order = query_order(rows["query_id"])
        if order is not None:
            rows = rows.take(order)
        grouped = rows.groupby("query_id", sort=False)
        queries = grouped.agg(session_id=("session_id", "first"), size=("label", "size"), positive=("label", "max"))
        return cls(source, queries, rows["label"].to_numpy(dtype=np.int8), order)

    def selection(self, sessions, *, positives_only):
        mask = self.queries["session_id"].isin(sessions).to_numpy()
        if positives_only:
            mask = mask & (self.queries["positive"].to_numpy() == 1)
        sizes = self.queries["size"].to_numpy(dtype=np.int32)
        rows = np.flatnonzero(np.repeat(mask, sizes)).astype(np.int32)
        return rows, sizes[mask]


def scan_shards(paths, *, matching_features=True):
    shards, seen = [], {}
    for path in paths:
        source = FeatureFile(path)
        if matching_features and shards and source.features != shards[0].source.features:
            raise ValueError(f"{path} has a different feature schema than {shards[0].source.path}.")
        shard = RankerShard.scan(source)
        for query in shard.queries.index:
            if query in seen:
                raise ValueError(f"Query {query} appears in both {seen[query].name} and {source.path.name}; "
                                 "chunks must cover disjoint sessions.")
            seen[query] = source.path
        print(f"  {source.path.name}: {len(shard.labels):,} rows, {len(shard.queries):,} queries, "
              f"{shard.queries['session_id'].nunique():,} sessions", flush=True)
        shards.append(shard)
    return shards


def session_ids(shards):
    return {session for shard in shards for session in shard.queries["session_id"]}


class ShardMatrix:
    """One shared float32 matrix cache for a list of LightGBM Sequences."""

    def __init__(self, features):
        self.features = features
        self.clear()

    def clear(self):
        self.shard = self.matrix = None

    def get(self, shard):
        if shard is not self.shard:
            self.clear()
            matrix = np.empty((len(shard.labels), len(self.features)), dtype=np.float32)
            start = 0
            for batch in shard.source.batches(self.features):
                stop = start + len(batch)
                matrix[start:stop] = batch[self.features].to_numpy(dtype=np.float32, na_value=np.nan)
                start = stop
            if start != len(matrix):
                raise ValueError(f"{shard.source.path} changed while it was being read.")
            self.shard, self.matrix = shard, matrix
        return self.matrix


class ShardSequence(lgb.Sequence):
    batch_size = CHUNK_ROWS

    def __init__(self, shard, rows, cache):
        self.shard = shard
        self.rows = rows if shard.order is None else shard.order[rows]
        self.cache = cache

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        values = self.cache.get(self.shard)[self.rows[index]]
        # LightGBM's bin sampler expects doubles for individual sampled rows.
        # Bulk pushes accept float32 and never require a double feature table.
        return values.astype(np.float64) if np.isscalar(index) else values


def build_binned_dataset(shards, sessions, features, params, *, reference=None):
    cache = ShardMatrix(features)
    sequences, labels, groups = [], [], []
    for shard in shards:
        rows, sizes = shard.selection(sessions, positives_only=True)
        if len(rows):
            sequences.append(ShardSequence(shard, rows, cache))
            labels.append(shard.labels[rows])
            groups.append(sizes)
    if not sequences:
        raise ValueError("No query with a positive candidate in train or validation.")

    data = lgb.Dataset(
        sequences, label=np.concatenate(labels), group=np.concatenate(groups),
        feature_name=features, reference=reference, params=params, free_raw_data=True,
    )
    try:
        data.construct()
    finally:
        cache.clear()
    return data
