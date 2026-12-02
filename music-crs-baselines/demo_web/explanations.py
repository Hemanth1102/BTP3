"""Short labels for the main ranker's positive contributions."""

FEATURE_LABELS = {
    "artist_streak_last": "same artist streak",
    "album_streak_last": "same album streak",
    "session_bm25_score_norm": "matches your request + recent tracks",
    "cooc_track_score": "often played together",
    "rrf_sum_z": "strong agreement across retrievers",
    "rrf_rank_in_pool": "highly ranked across retrievers",
    "rrf_sum": "agreement across retrievers",
    "num_sources": "found by several retrievers",
    "best_rank": "ranked highly by a retriever",
    "anchor_tag_overlap": "shares tags with earlier tracks",
    "user_cf_sim": "similar to your listening profile",
    "last_anchors_same_artist": "the last tracks shared an artist",
    "last_anchors_same_album": "the last tracks shared an album",
    "fp_bm25_session_score_pct_in_pool": "matches this conversation",
    "candidate_popularity": "popular track",
    "popularity_rank_in_pool": "popular among the candidates",
    "emb_clap_centroid_sim": "sounds like earlier tracks",
    "album_unplayed_count": "more tracks from a familiar album",
    "candidate_year": "release year",
    "same_artist_as_last_anchor": "same artist as the last track",
    "same_album_as_last_anchor": "same album as the last track",
    "title_match": "matches a requested title",
    "album_match": "matches a requested album",
    "artist_match": "matches a requested artist",
    "genre_match": "matches a requested genre",
}


def track_explanations(ranker, features, track_ids):
    if not track_ids:
        return {}
    by_track = {row["track_id"]: row for row in features}
    contributions = ranker.predict_contributions([by_track[track_id] for track_id in track_ids])
    explanations = {}
    for track_id, row in zip(track_ids, contributions):
        positive = [(name, float(value)) for name, value in zip(ranker.feature_names, row[:-1]) if value > 0]
        explanations[track_id] = [
            {"feature": name, "label": FEATURE_LABELS.get(name, name), "value": value}
            for name, value in sorted(positive, key=lambda pair: -pair[1])[:3]
        ]
    return explanations
