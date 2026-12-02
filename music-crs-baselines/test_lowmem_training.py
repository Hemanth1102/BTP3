"""Synthetic-only coverage for Parquet conversion, fitting, and evaluation."""

import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from recommender_v2.training import to_parquet, train_ranker


FEATURES = ["f1", "f2", "rrf_sum", "has_user", "bm25_present"]


def make_shard(path, sessions, features=FEATURES):
    rows = []
    for session in sessions:
        for turn in range(1, 9):
            positive = int((session + turn) % 5 != 0)
            for candidate in range(5):
                label = int(positive and candidate == (session + turn) % 5)
                rows.append({
                    "query_id": f"{session:04}:{turn}", "session_id": f"{session:04}",
                    "track_id": f"{candidate:03}", "user_id": "NA" if session % 2 else "",
                    "turn_number": turn, "label": label, "query_has_positive": positive,
                    "f1": 0.123456789 + label + candidate / 1000.0,
                    "f2": np.nan if candidate % 2 else np.sin(session + candidate),
                    "rrf_sum": (candidate + 1) / 17, "has_user": session % 2,
                    "bm25_present": 1.0 if candidate % 2 else np.nan,
                })
    frame = pd.DataFrame(rows)
    frame[[name for name in frame if name not in FEATURES or name in features]].to_csv(path, index=False)
    Path(f"{path}.meta.json").write_text(json.dumps({"feature_names": features}), encoding="utf-8")
    return frame


def check_conversion(root):
    path = root / "train_a.csv"
    frame = make_shard(path, range(10))
    target = to_parquet.convert(path, chunksize=31)
    readback = pd.read_parquet(target)
    assert pq.ParquetFile(target).num_row_groups > 1
    schema = pq.ParquetFile(target).schema_arrow
    for name in ("f1", "f2", "rrf_sum"):
        assert schema.field(name).type == pa.float32()
        np.testing.assert_allclose(readback[name], frame[name], rtol=1e-7, equal_nan=True)
    for name in ("label", "query_has_positive", "has_user", "bm25_present"):
        assert schema.field(name).type == pa.int8()
        np.testing.assert_array_equal(readback[name].to_numpy(dtype=float, na_value=np.nan), frame[name])
    assert (readback["session_id"] == frame["session_id"]).all()
    assert (readback["track_id"] == frame["track_id"]).all()
    assert readback.loc[readback["has_user"] == 1, "user_id"].eq("NA").all()
    assert readback.loc[readback["has_user"] == 0, "user_id"].isna().all()
    assert Path(f"{target}.meta.json").read_bytes() == Path(f"{path}.meta.json").read_bytes()
    existing = target.read_bytes()
    to_parquet.convert(path, chunksize=40)
    assert target.read_bytes() == existing
    to_parquet.convert(path, chunksize=40, overwrite=True)
    assert pq.ParquetFile(target).num_row_groups == 10

    loaded_csv, _ = train_ranker.load_dataset(path)
    loaded_parquet, _ = train_ranker.load_dataset(target)
    assert {str(loaded_csv[name].dtype) for name in FEATURES} == {"float32"}
    assert "user_id" not in loaded_csv and "track_id" not in loaded_csv
    for name in FEATURES:
        np.testing.assert_array_equal(loaded_csv[name], loaded_parquet[name].to_numpy(dtype=np.float32, na_value=np.nan))
    print("OK streamed Parquet round-trip, types, missing values, manifest, skip and overwrite")
    return path


def check_training_and_eval(root, train_a):
    train_b = root / "train_b.csv"
    val_a, val_b = root / "val_a.csv", root / "val_b.csv"
    make_shard(train_b, range(10, 20))
    make_shard(val_a, range(20, 25))
    make_shard(val_b, range(25, 30))
    for path in (train_b, val_a, val_b):
        to_parquet.convert(path, chunksize=37)
    dirs = {}
    for extension in (".csv", ".parquet"):
        out = root / extension[1:]
        dirs[extension] = out
        train_ranker.main([
            "--train", *(str(p.with_suffix(extension)) for p in (train_a, train_b)),
            "--val", *(str(p.with_suffix(extension)) for p in (val_a, val_b)),
            "--num-rounds", "5", "--early-stopping", "3", "--min-data-in-leaf", "1",
            "--output-dir", str(out), "--num-threads", "2",
        ])
        config = json.loads((out / "ranker_config.json").read_text(encoding="utf-8"))
        assert config["params"]["deterministic"] and config["val_queries_all"] == 80
        assert config["train_queries"] == sum((session + turn) % 5 != 0 for session in range(20) for turn in range(1, 9))
    assert (dirs[".csv"] / "ranker.txt").read_bytes() == (dirs[".parquet"] / "ranker.txt").read_bytes()
    print("OK multi-file validation and bit-identical deterministic CSV and Parquet models")

    old_data = root / "old_train.csv"
    make_shard(old_data, range(20), ["f1", "rrf_sum"])
    old_dir = root / "old"
    train_ranker.main(["--train", str(old_data), "--final-rounds", "3", "--min-data-in-leaf", "1",
                       "--output-dir", str(old_dir), "--num-threads", "2"])

    model = str(dirs[".parquet"] / "ranker.txt")
    files = [str(val_a), str(val_b.with_suffix(".parquet"))]
    old_model = str(old_dir / "ranker.txt")
    for tag, file_args in [("multi", ["--eval-model", model, "--val", *files]),
                           ("inline", ["--eval-model", model, *files])]:
        train_ranker.main([*file_args, "--compare-model", old_model, "--seed", "227",
                           "--output-dir", str(root), "--tag", tag, "--num-threads", "2"])
    result = json.loads((root / "eval_multi.json").read_text(encoding="utf-8"))
    assert result == json.loads((root / "eval_inline.json").read_text(encoding="utf-8"))
    assert result["queries"] == 80 and result["sessions"] == 10
    assert result["bootstrap"] == {"resamples": 1000, "seed": 227}
    assert set(result["comparisons"]) == {"lightgbm - rrf_sum", "lightgbm - old_lightgbm"}
    assert set(result["by_turn"]) == set(map(str, range(1, 9)))
    assert {name: row["queries"] for name, row in result["by_has_user"].items()} == {"0": 40, "1": 40}
    assert all({"ndcg@20", "hit@20"} <= set(metrics) for metrics in result["metrics"].values())
    print("OK evaluation aggregates CSV and Parquet, compares a feature subset, and reports the same paired CIs twice")

    # Train the old model on a feature that the new validation shards lack.
    incompatible = root / "incompatible.csv"
    extra = pd.read_csv(old_data).assign(extra_feature=np.arange(20 * 8 * 5) % 7)
    extra.to_csv(incompatible, index=False)
    Path(f"{incompatible}.meta.json").write_text(json.dumps({"feature_names": ["extra_feature"]}), encoding="utf-8")
    bad_dir = root / "incompatible_model"
    train_ranker.main(["--train", str(incompatible), "--final-rounds", "2", "--min-data-in-leaf", "1",
                       "--output-dir", str(bad_dir), "--num-threads", "2"])
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        train_ranker.main(["--eval-model", model, "--val", *files, "--compare-model", str(bad_dir / "ranker.txt"),
                           "--output-dir", str(root), "--tag", "incompatible", "--num-threads", "2"])
    failed = json.loads((root / "eval_incompatible.json").read_text(encoding="utf-8"))
    assert "Cannot compare the old model" in output.getvalue() and "extra_feature" in failed["compare_model_error"]
    assert set(failed["comparisons"]) == {"lightgbm - rrf_sum"}
    print("OK incompatible old model is explained and evaluation still reports the RRF comparison")


def check_paired_bootstrap():
    query_ids = ["q1", "q2", "q3", "q4", "q5"]
    delta = pd.Series([1.0, 0.5, -1.0, 0.25, 0.0], index=query_ids)
    sessions = pd.Series(["a", "a", "b", "c", "c"], index=query_ids)
    mean, ci = train_ranker.session_bootstrap(delta, sessions, seed=17)
    same_mean, same_ci = train_ranker.session_bootstrap(delta, sessions.iloc[::-1], seed=17)
    idx = np.random.RandomState(17).randint(0, 3, size=(1000, 3))
    expected = np.array([1.5, -1.0, 0.25])[idx].sum(axis=1) / np.array([2, 1, 2])[idx].sum(axis=1)
    assert mean == same_mean == delta.mean()
    np.testing.assert_array_equal(ci, same_ci)
    np.testing.assert_array_equal(ci, np.percentile(expected, [2.5, 97.5]))
    print("OK paired bootstrap is reproducible and resamples whole sessions")


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        root = Path(directory)
        check_training_and_eval(root, check_conversion(root))
        check_paired_bootstrap()
    print("All low-memory training checks passed.")
