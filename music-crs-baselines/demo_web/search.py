"""An in-memory search index over the same catalogue used by inference."""

import ast
import math

from recommender_v2.text_norm import normalize_name


def track_title(value):
    # Some catalogue titles are stored as a string representation of a list.
    if isinstance(value, str) and value.startswith("[") and value.endswith("]"):
        try:
            value = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            pass
    if isinstance(value, list):
        return next((title for title in value if isinstance(title, str) and title.strip()), "")
    return str(value or "")


class CatalogueSearch:
    def __init__(self, metadata):
        self.tracks = {}
        entries = []
        for track_id, row in metadata.items():
            title = track_title(row.get("track_name"))
            artists = row.get("artist_names") or []
            albums = row.get("album_names") or []
            self.tracks[track_id] = {
                "track_id": track_id,
                "title": title or track_id,
                "artist": ", ".join(artists),
                "album": ", ".join(albums),
                "year": row.get("year"),
                "tags": list((row.get("genres") or [])[:3]),
            }
            fields = tuple(filter(None, map(normalize_name, [title, *artists, *albums])))
            popularity = row.get("popularity")
            if popularity is None or not math.isfinite(popularity):
                popularity = -math.inf
            entries.append((-popularity, track_id, fields, " ".join(fields)))
        self.entries = sorted(entries)

    def describe(self, track_id):
        return self.tracks.get(track_id) or {
            "track_id": track_id, "title": track_id, "artist": "", "album": "", "year": None, "tags": [],
        }

    def search(self, query, limit=30):
        query = normalize_name(query)
        if not query:
            return []
        tokens = query.split()
        exact, prefix, partial = [], [], []
        for _, track_id, fields, combined in self.entries:
            if query in fields:
                exact.append(track_id)
                if len(exact) == limit:
                    break
            elif any(field.startswith(query) for field in fields):
                if len(prefix) < limit:
                    prefix.append(track_id)
            elif len(partial) < limit and all(token in combined for token in tokens):
                partial.append(track_id)
        return [self.tracks[track_id] for track_id in (exact + prefix + partial)[:limit]]
