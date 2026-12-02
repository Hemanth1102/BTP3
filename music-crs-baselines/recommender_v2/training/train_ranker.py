"""Train or evaluate the LightGBM LambdaRank model on CSV and Parquet chunks.

Training and early stopping use only queries with a retrieved gold track.
Reported metrics include all queries, with retrieval misses counted as zero.
"""

import argparse
import gc
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import psutil

from .feature_files import CHUNK_ROWS
from .ranker_data import build_binned_dataset, load_dataset, scan_shards, session_ids


TRAINING_DIR = Path(__file__).resolve().parent
BOOTSTRAP_RESAMPLES = 1000


def split_by_session(sessions, val_fraction, seed):
    session_array = np.array(sorted(sessions))
    np.random.RandomState(seed).shuffle(session_array)
    n_val = max(1, int(round(len(sessions) * val_fraction)))
    val = set(session_array[:n_val])
    return sessions - val, val


def print_rss(stage):
    info = psutil.Process().memory_info()
    if hasattr(info, "peak_wset"):
        peak = info.peak_wset  # Windows process peak working set
    else:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform != "darwin":
            peak *= 1024
    print(f"{stage}: peak RSS {peak / 2**30:.2f} GiB ({peak / 2**20:,.0f} MiB), "
          f"current RSS {info.rss / 2**30:.2f} GiB", flush=True)


def describe(name, shards, sessions):
    queries = pd.concat([shard.queries[shard.queries["session_id"].isin(sessions)] for shard in shards])
    found = int(queries["positive"].sum())
    share = found / len(queries) if len(queries) else 0.0
    print(f"  {name:<11} rows={queries['size'].sum():>9,}  queries={len(queries):>6,}  "
          f"sessions={queries['session_id'].nunique():>5,}  queries with positive={found:>6,} ({share:.1%})")
    return found


def query_results(df, scores, k=20):
    """Compute single-gold metrics in deterministic candidate-union tie order."""
    query = df["query_id"]
    scores = pd.Series(np.asarray(scores, dtype=np.float64), index=df.index)
    ranks = scores.groupby(query, sort=False).rank(method="first", ascending=False)
    gold = df["label"] == 1
    recommended = gold & np.isfinite(scores)
    gold_rank = pd.Series(ranks[recommended].to_numpy(), index=query[recommended])
    positions = gold_rank.reindex(query.drop_duplicates()).to_numpy()
    in_top = positions <= k
    in_top10 = positions <= 10
    return pd.DataFrame({
        f"ndcg@{k}": np.where(in_top, 1.0 / np.log2(positions + 1.0), 0.0),
        "ndcg@10": np.where(in_top10, 1.0 / np.log2(positions + 1.0), 0.0),
        f"hit@{k}": in_top, "hit@1": positions == 1,
        "pool_recall": query.drop_duplicates().isin(query[gold]).to_numpy(),
    }, index=pd.Index(query.drop_duplicates(), name="query_id"))


def aggregate(per_query):
    return {**{name: float(value) for name, value in per_query.mean().items()}, "queries": len(per_query)}


def evaluate_scores(df, scores, k=20):
    return aggregate(query_results(df, scores, k))


def query_ndcg(df, scores, k=20):
    return query_results(df, scores, k)[f"ndcg@{k}"]


def session_bootstrap(per_query, sessions, n_boot=BOOTSTRAP_RESAMPLES, seed=0):
    """Resample whole sessions and retain the per-query weighting."""
    g = per_query.groupby(sessions.reindex(per_query.index)).agg(["sum", "count"])
    sums, counts = g["sum"].to_numpy(), g["count"].to_numpy()
    rng = np.random.RandomState(seed)
    # Bound the temporary resampling arrays if there are thousands of sessions.
    means = []
    for start in range(0, n_boot, 100):
        idx = rng.randint(0, len(g), size=(min(100, n_boot - start), len(g)))
        means.extend(sums[idx].sum(axis=1) / counts[idx].sum(axis=1))
    return float(sums.sum() / counts.sum()), np.percentile(means, [2.5, 97.5])


def retriever_baseline_scores(df, retriever):
    # A missing rank outside a retriever's list never takes a slot.
    rank = df[f"{retriever}_rank"].to_numpy(dtype=np.float64)
    return np.where(np.isnan(rank), -np.inf, -rank)


def retriever_names(features):
    return sorted(name[:-5] for name in features
                  if name.endswith("_rank") and f"{name[:-5]}_present" in features)


def score_shards(shards, sessions, models, *, num_threads, retrievers=()):
    model_columns = {key: model.feature_name() for key, model in models.items()}
    columns = list(dict.fromkeys([*(name for names in model_columns.values() for name in names),
                                 "rrf_sum", *(f"{r}_{kind}" for r in retrievers for kind in ("rank", "present"))]))
    info, scored = [], []
    used_retrievers = set()
    for shard in shards:
        if not shard.queries["session_id"].isin(sessions).any():
            continue
        frame, _ = load_dataset(shard.source, columns)
        in_split = frame["session_id"].isin(sessions)
        if not in_split.all():
            frame = frame.loc[in_split]
        query_info = frame[["query_id", "session_id", "turn_number", *(["has_user"] if "has_user" in frame else [])]]
        info.append(query_info.drop_duplicates("query_id").set_index("query_id"))
        scores = {"rrf_sum": frame["rrf_sum"].to_numpy()}
        for key, model in models.items():
            prediction = np.empty(len(frame), dtype=np.float64)
            for start in range(0, len(frame), CHUNK_ROWS):
                stop = min(start + CHUNK_ROWS, len(frame))
                batch = frame.iloc[start:stop][model_columns[key]].to_numpy(dtype=np.float32, na_value=np.nan)
                prediction[start:stop] = model.predict(batch, num_threads=num_threads)
            scores[key] = prediction
        for name in retrievers:
            scores[f"only_{name}"] = retriever_baseline_scores(frame, name)
            if frame[f"{name}_present"].sum() > 0:
                used_retrievers.add(name)
        scored.append({key: query_results(frame, values) for key, values in scores.items()})
        del frame, scores, query_info
    if not info:
        raise ValueError("No queries to evaluate.")
    metrics = {key: pd.concat([chunk[key] for chunk in scored]) for key in scored[0]
               if not key.startswith("only_") or key[5:] in used_retrievers}
    return pd.concat(info), metrics


def print_metrics(results, title):
    print(f"\n{title}")
    print(f"  {'ranker':<22}{'nDCG@20':>9}{'nDCG@10':>9}{'Hit@20':>9}{'Hit@1':>8}")
    for name, m in sorted(results.items(), key=lambda item: -item[1]["ndcg@20"]):
        print(f"  {name:<22}{m['ndcg@20']:>9.4f}{m['ndcg@10']:>9.4f}{m['hit@20']:>9.4f}{m['hit@1']:>8.4f}")
    print(f"  pool recall (upper bound for Hit@20): {results['lightgbm']['pool_recall']:.4f}")


def report(info, per_ranker, seed):
    per_q = {name: data["ndcg@20"] for name, data in per_ranker.items()}
    sessions = info["session_id"]
    print(f"\nnDCG@20 over {len(sessions)} queries ({sessions.nunique()} sessions), "
          f"95% CI by session bootstrap ({BOOTSTRAP_RESAMPLES:,} resamples):")
    intervals = {}
    for name, values in sorted(per_q.items(), key=lambda item: -item[1].mean()):
        mean, interval = session_bootstrap(values, sessions, seed=seed)
        intervals[name] = interval.tolist()
        print(f"  {name:<22} {mean:.4f}  [{interval[0]:.4f}, {interval[1]:.4f}]")

    comparisons = {}
    for ref in ("rrf_sum", "old_lightgbm", "only_item_metadata"):
        if ref in per_q:
            diff = per_q["lightgbm"] - per_q[ref]
            mean, interval = session_bootstrap(diff, sessions, seed=seed)
            label = f"lightgbm - {ref}"
            comparisons[label] = {"mean": mean, "ci95": interval.tolist()}
            print(f"  {label}: {mean:+.4f}  95% CI [{interval[0]:+.4f}, {interval[1]:+.4f}]")

    names = [name for name in ("lightgbm", "rrf_sum", "old_lightgbm") if name in per_q]

    def breakdown(label, entries):
        print(f"\nnDCG@20 by group ({label}; {' | '.join(names)}):")
        by_group = {}
        for key, name, mask in entries:
            ids = info.index[mask]
            values = {ranker: float(per_q[ranker].loc[ids].mean()) if len(ids) else None for ranker in names}
            by_group[str(key)] = {"queries": len(ids), "ndcg@20": values}
            display = " | ".join(f"{value:.4f}" if value is not None else "n/a" for value in values.values())
            print(f"  {name:<22} queries={len(ids):>5}   {display}")
        return by_group

    by_turn = breakdown("turn", [(t, f"turn {t}", info["turn_number"] == t) for t in range(1, 9)])
    by_user = {}
    if "has_user" in info:
        by_user = breakdown("has_user", [(int(has_user), name, info["has_user"].eq(has_user).fillna(False))
                                         for has_user, name in [(False, "no user_id"), (True, "with user_id")]])
    else:
        print("  has_user breakdown unavailable: the files have no has_user column.")
    return {"ndcg_at_20_ci95": intervals, "comparisons": comparisons, "by_turn": by_turn, "by_has_user": by_user}


def model_file(path):
    path = Path(path)
    return path / "ranker.txt" if path.is_dir() else path


def open_model(path, shards):
    path = model_file(path)
    model = lgb.Booster(model_file=str(path))
    features = model.feature_name()
    manifest = path.with_name("ranker_features.json")
    if path.name == "ranker.txt" and manifest.is_file() and json.loads(manifest.read_text(encoding="utf-8")) != features:
        raise ValueError(f"{manifest} disagrees with the features stored in {path}.")
    for shard in shards:
        missing = [name for name in features if name not in shard.source.columns]
        if missing:
            raise ValueError(f"{shard.source.path.name} lacks {len(missing)} features required by "
                             f"{path} (e.g. {missing[:5]}).")
    return model


def run_eval(args, shards, out_dir, path):
    new = open_model(path, shards)
    models = {"lightgbm": new}
    comparison_error = None
    if args.compare_model:
        try:
            models["old_lightgbm"] = open_model(args.compare_model, shards)
        except (ValueError, OSError, lgb.basic.LightGBMError) as exc:
            comparison_error = str(exc)
            print(f"Cannot compare the old model: {comparison_error}")

    info, per_ranker = score_shards(shards, session_ids(shards), models, num_threads=args.num_threads)
    metrics = {name: aggregate(data) for name, data in per_ranker.items()}
    print_metrics(metrics, "Official-style metrics (single gold track per query):")
    result = {
        "model": str(path), "compare_model": args.compare_model, "compare_model_error": comparison_error,
        "files": [str(shard.source.path) for shard in shards], "queries": len(info),
        "sessions": int(info["session_id"].nunique()), "metrics": metrics,
        "bootstrap": {"seed": args.seed, "resamples": BOOTSTRAP_RESAMPLES},
        **report(info, per_ranker, args.seed),
    }
    print_rss("After evaluation")
    output = out_dir / f"eval_{args.tag or path.stem}.json"
    output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Wrote evaluation: {output}")


def run_cv(shards, features, params, args):
    sessions = np.array(sorted(session_ids(shards)))
    np.random.RandomState(args.seed).shuffle(sessions)
    all_sessions = set(sessions)
    infos, folds = [], []
    for i, fold in enumerate(np.array_split(sessions, args.cv_folds), 1):
        fitted = build_binned_dataset(shards, all_sessions - set(fold), features, params)
        print_rss(f"Fold {i} after loading and binning")
        model = lgb.train(params, fitted, num_boost_round=args.cv_rounds)
        del fitted
        gc.collect()
        print_rss(f"Fold {i} after training")
        info, metrics = score_shards(shards, set(fold), {"lightgbm": model}, num_threads=args.num_threads,
                                     retrievers=retriever_names(features))
        infos.append(info)
        folds.append(metrics)
        print(f"  fold {i}/{args.cv_folds}: {len(fold)} sessions held out")
    per_ranker = {key: pd.concat([fold[key] for fold in folds]) for key in folds[0]
                  if all(key in fold for fold in folds)}
    print_metrics({name: aggregate(data) for name, data in per_ranker.items()}, "Cross-validation:")
    report(pd.concat(infos), per_ranker, args.seed)


def fit(shards, features, params, args, out_dir):
    sessions = session_ids(shards)
    config = {"train_file": args.train, "seed": args.seed, "params": params, "lightgbm_version": lgb.__version__}
    if args.cv_folds:
        if not 2 <= args.cv_folds <= len(sessions):
            raise ValueError("--cv-folds must be between 2 and the number of sessions.")
        print(f"\n{args.cv_folds}-fold session-grouped CV, {args.cv_rounds} rounds/fold")
        run_cv(shards, features, params, args)
        return

    if args.final_rounds:
        train_queries = describe("train", shards, sessions)
        dtrain = build_binned_dataset(shards, sessions, features, params)
        gc.collect()
        print_rss("After loading and binning training data")
        print(f"\nFinal fit on all data: {args.final_rounds} rounds")
        model = lgb.train(params, dtrain, num_boost_round=args.final_rounds)
        del dtrain
        gc.collect()
        print_rss("After training")
        config.update(mode="final fit on all data", rounds=args.final_rounds, train_queries=train_queries)
        best_iter = model.current_iteration()
    else:
        val_shards = scan_shards(args.val) if args.val else shards
        if args.val:
            if val_shards[0].source.features != features:
                raise ValueError("Train and validation files have different feature schemas.")
            train_sessions, val_sessions = sessions, session_ids(val_shards)
            overlap = train_sessions & val_sessions
            if overlap:
                raise ValueError(f"{len(overlap)} sessions appear in both train and validation.")
        else:
            train_sessions, val_sessions = split_by_session(sessions, args.val_fraction, args.seed)

        train_queries = describe("train", shards, train_sessions)
        describe("validation", val_shards, val_sessions)
        params.update(metric="ndcg", ndcg_eval_at=[20])
        dtrain = build_binned_dataset(shards, train_sessions, features, params)
        print_rss("After loading and binning training data")
        dval = build_binned_dataset(val_shards, val_sessions, features, params, reference=dtrain)
        gc.collect()
        print_rss("After loading and binning validation data")
        print("Training LightGBM LambdaRank...")
        model = lgb.train(params, dtrain, num_boost_round=args.num_rounds, valid_sets=[dval], valid_names=["val"],
                          callbacks=[lgb.early_stopping(args.early_stopping, first_metric_only=True), lgb.log_evaluation(25)])
        del dtrain, dval
        gc.collect()
        print_rss("After training")
        best_iter = model.best_iteration or model.current_iteration()
        print(f"Best iteration: {best_iter}")
        info, per_ranker = score_shards(val_shards, val_sessions, {"lightgbm": model}, num_threads=args.num_threads,
                                        retrievers=retriever_names(features))
        results = {name: aggregate(data) for name, data in per_ranker.items()}
        print_metrics(results, "Validation (all queries, misses count as 0):")
        config.update(val_file=args.val or f"split of train, fraction={args.val_fraction}", best_iteration=best_iter,
                      train_queries=train_queries, val_queries_all=len(info), validation_metrics=results)

    gain = model.feature_importance(importance_type="gain")
    print("\nTop features by gain:")
    for name, value in sorted(zip(features, gain), key=lambda item: -item[1])[:15]:
        print(f"  {name:<28}{value:>14.1f}")
    path = out_dir / "ranker.txt"
    model.save_model(str(path), num_iteration=best_iter)
    (out_dir / "ranker_features.json").write_text(json.dumps(features, indent=2), encoding="utf-8")
    (out_dir / "ranker_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"\nSaved model: {path}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", nargs="+", default=["training_data_train.csv"], help="CSV or Parquet training chunks.")
    p.add_argument("--val", nargs="+", help="Separate validation/evaluation files. Training defaults to a session split.")
    p.add_argument("--val-fraction", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", help="Defaults to the model's folder for evaluation or the training module for training.")
    p.add_argument("--num-rounds", type=int, default=2000)
    p.add_argument("--early-stopping", type=int, default=50)
    p.add_argument("--learning-rate", type=float, default=0.05)
    p.add_argument("--num-leaves", type=int, default=31)
    p.add_argument("--min-data-in-leaf", type=int, default=50)
    p.add_argument("--feature-fraction", type=float, default=0.8)
    p.add_argument("--num-threads", type=int, default=min(8, psutil.cpu_count(logical=False) or 1))
    p.add_argument("--cv-folds", type=int, default=0, help="Session-grouped CV, with no model saved.")
    p.add_argument("--cv-rounds", type=int, default=100)
    p.add_argument("--eval-model", nargs="+", metavar="PATH", help="Ranker file or directory, optionally followed by evaluation files.")
    p.add_argument("--compare-model", help="Old ranker to score on the same evaluation files.")
    p.add_argument("--tag", help="Evaluation report suffix. Defaults to the new model's filename stem.")
    p.add_argument("--final-rounds", type=int, default=0, help="Fit all training sessions without a validation split.")
    args = p.parse_args(argv)
    if args.compare_model and not args.eval_model:
        p.error("--compare-model requires --eval-model")
    if args.tag and (Path(args.tag).name != args.tag or args.tag in (".", "..")):
        p.error("--tag must be a filename suffix")

    try:
        if args.eval_model:
            model, *inline_files = args.eval_model
            if inline_files and args.val:
                p.error("Pass evaluation files inline or with --val, not both")
            paths = args.val or inline_files or args.train
            path = model_file(model)
            out_dir = Path(args.output_dir) if args.output_dir else path.parent
            out_dir.mkdir(parents=True, exist_ok=True)
            print("Loading evaluation data...")
            shards = scan_shards(paths, matching_features=False)
            print_rss("After loading evaluation query metadata")
            run_eval(args, shards, out_dir, path)
            return

        out_dir = Path(args.output_dir) if args.output_dir else TRAINING_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        print("Loading training data...")
        shards = scan_shards(args.train)
        features = shards[0].source.features
        print(f"Loaded {sum(len(shard.labels) for shard in shards):,} rows across {len(shards)} training files, "
              f"{len(features)} features")
        print_rss("After loading training query metadata")
        params = {
            "objective": "lambdarank", "learning_rate": args.learning_rate, "num_leaves": args.num_leaves,
            "min_data_in_leaf": args.min_data_in_leaf, "feature_fraction": args.feature_fraction,
            "lambdarank_truncation_level": 40, "seed": args.seed, "deterministic": True,
            # Row-wise training keeps a second copy of the binned dataset.
            "force_col_wise": True, "num_threads": args.num_threads, "verbosity": -1,
        }
        fit(shards, features, params, args, out_dir)
    except (ValueError, OSError) as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    main()
