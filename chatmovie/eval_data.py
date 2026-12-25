"""
Step 1 of the multi-model evaluation: build the evaluation data from MovieLens.

What this script does (run it from the project folder, e.g. C:\\Users\\SOWMYA\\chatmovie):
  1. Reads ml-latest-small (ratings.csv, movies.csv).
  2. Picks N_EVAL_USERS evaluation users (fixed seed) who have enough ratings.
  3. Writes two NEW tables into concierge.db (it never touches your `movies` or profile tables):
       - ratings      : every rating (user_id, movie_id, rating, ts)
       - eval_movies  : movie stats computed ONLY from non-evaluation users (no leakage of
                        the held-out ratings into avg_rating / num_ratings)
  4. For each evaluation user, splits their ratings BY TIME: oldest 60% = profile slice,
     next 20% = validation slice, newest 20% = test slice.
  5. Builds, per user and per split, a taste profile (from history only) and a candidate pool
     of ~POOL_SIZE movies that contains the user's held-out liked movies.
  6. Saves everything to eval_cases.json and prints one case plus sanity checks.

IMPORTANT for the harness: `user_id`, `movie_id` and `label` in eval_cases.json are INTERNAL.
Never put them in a prompt or tool result shown to a model - only title / year / genres.
"""
import argparse
import collections
import csv
import json
import os
import random
import re
import sqlite3

HERE = os.path.dirname(os.path.abspath(__file__))

# ----- settings (see PROGRESS.md "PLAN v2") ---------------------------------------------
SEED = 42
N_EVAL_USERS = 30
LIKED_THRESHOLD = 4.0        # rating >= 4 (0.5-5 scale) counts as "liked"
DISLIKED_THRESHOLD = 2.5     # rating <= 2.5 counts as "disliked"
MIN_RATINGS = 50             # a user needs at least this many ratings to be an eval user
MIN_LIKED_PER_SLICE = 5      # liked movies needed in BOTH the validation and test slices
PROFILE_FRAC, VAL_FRAC = 0.6, 0.2   # remaining 20% = test
POOL_SIZE = 100
MAX_POSITIVES = 20           # cap on liked movies per pool (keeps the random baseline sensible)
MAX_KNOWN_NEGATIVES = 20     # cap on "rated below 4" movies added to the pool
MIN_STATS_RATINGS = 3        # a movie needs >= this many non-eval ratings to be in eval_movies
OBSCURE_MAX_RATINGS = 20     # movies with fewer non-eval ratings are flagged `obscure`
RECENT_RATINGS_SHOWN = 15
# ----------------------------------------------------------------------------------------


def parse_title(raw):
    """'Toy Story (1995)' -> ('Toy Story', 1995). Same rule as movies.py."""
    m = re.search(r"\((\d{4})\)\s*$", raw)
    year = int(m.group(1)) if m else None
    title = re.sub(r"\s*\(\d{4}\)\s*$", "", raw)
    return title, year


def read_movies(data_dir):
    movies = {}
    with open(os.path.join(data_dir, "movies.csv"), newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            title, year = parse_title(row["title"])
            genres = [g for g in row["genres"].split("|") if g and g != "(no genres listed)"]
            movies[int(row["movieId"])] = {"title": title, "year": year, "genres": genres}
    return movies


def read_ratings(data_dir):
    """Returns {user_id: [(ts, movie_id, rating), ...]} sorted by time (stable on ties)."""
    by_user = collections.defaultdict(list)
    with open(os.path.join(data_dir, "ratings.csv"), newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            by_user[int(row["userId"])].append(
                (int(row["timestamp"]), int(row["movieId"]), float(row["rating"])))
    for rows in by_user.values():
        rows.sort(key=lambda r: (r[0], r[1]))   # time, then movie id => deterministic
    return by_user


def split_user(rows):
    """Time-based split of one user's (already sorted) ratings."""
    n = len(rows)
    i1, i2 = int(n * PROFILE_FRAC), int(n * (PROFILE_FRAC + VAL_FRAC))
    return rows[:i1], rows[i1:i2], rows[i2:]


def n_liked(rows):
    return sum(1 for r in rows if r[2] >= LIKED_THRESHOLD)


def select_eval_users(by_user, rng):
    eligible = []
    for uid in sorted(by_user):
        rows = by_user[uid]
        if len(rows) < MIN_RATINGS:
            continue
        _, val, test = split_user(rows)
        if n_liked(val) >= MIN_LIKED_PER_SLICE and n_liked(test) >= MIN_LIKED_PER_SLICE:
            eligible.append(uid)
    if len(eligible) < N_EVAL_USERS:
        print(f"WARNING: only {len(eligible)} eligible users (wanted {N_EVAL_USERS}); using all.")
        chosen = eligible
    else:
        chosen = rng.sample(eligible, N_EVAL_USERS)
    return chosen, len(eligible)


def build_db(db_path, by_user, eval_users, movies):
    """(Re)create the `ratings` and `eval_movies` tables. Nothing else in the DB is touched."""
    eval_set = set(eval_users)
    conn = sqlite3.connect(db_path)
    conn.execute("DROP TABLE IF EXISTS ratings")
    conn.execute("CREATE TABLE ratings (user_id INTEGER, movie_id INTEGER, rating REAL, ts INTEGER)")
    totals = {}   # movie_id -> [sum, count], from NON-eval users only
    for uid, rows in by_user.items():
        conn.executemany("INSERT INTO ratings VALUES (?,?,?,?)",
                         [(uid, mid, rating, ts) for ts, mid, rating in rows])
        if uid in eval_set:
            continue
        for _, mid, rating in rows:
            t = totals.setdefault(mid, [0.0, 0])
            t[0] += rating
            t[1] += 1
    conn.execute("CREATE INDEX IF NOT EXISTS idx_ratings_user ON ratings(user_id)")

    conn.execute("DROP TABLE IF EXISTS eval_movies")
    conn.execute("""CREATE TABLE eval_movies (
        movie_id INTEGER PRIMARY KEY, title TEXT, year INTEGER,
        genres TEXT, avg_rating REAL, num_ratings INTEGER)""")
    stats = {}
    for mid, (total, count) in totals.items():
        if count < MIN_STATS_RATINGS or mid not in movies:
            continue
        m = movies[mid]
        avg10 = round(total / count * 2, 2)          # same 0-10 scale as the `movies` table
        stats[mid] = {"avg_rating": avg10, "num_ratings": count}
        conn.execute("INSERT INTO eval_movies VALUES (?,?,?,?,?,?)",
                     (mid, m["title"], m["year"], "|".join(m["genres"]), avg10, count))
    conn.commit()
    conn.close()
    return stats


def label(movies, mid):
    m = movies[mid]
    return f"{m['title']} ({m['year']})" if m["year"] else m["title"]


def build_profile(history, movies):
    """Taste profile built ONLY from `history` rows [(ts, movie_id, rating), ...]."""
    liked = [r for r in history if r[2] >= LIKED_THRESHOLD]
    disliked = [r for r in history if r[2] <= DISLIKED_THRESHOLD]
    liked_genres = collections.Counter(g for r in liked for g in movies[r[1]]["genres"])
    disliked_genres = collections.Counter(g for r in disliked for g in movies[r[1]]["genres"])
    avoid = [g for g, c in disliked_genres.most_common()
             if c >= 3 and c > liked_genres.get(g, 0)][:3]
    liked_top = sorted(liked, key=lambda r: (-r[2], -r[0], r[1]))[:8]
    disliked_top = sorted(disliked, key=lambda r: (r[2], -r[0], r[1]))[:4]
    recent = history[-RECENT_RATINGS_SHOWN:]
    return {
        "favorite_genres": [g for g, _ in liked_genres.most_common(5)],
        "genres_to_avoid": avoid,
        "liked_examples": [label(movies, r[1]) for r in liked_top],
        "disliked_examples": [label(movies, r[1]) for r in disliked_top],
        "average_rating_given": round(sum(r[2] for r in history) / len(history), 2),
        "rating_scale": "0.5 to 5 stars",
        "recent_ratings": [
            {"title": movies[r[1]]["title"], "year": movies[r[1]]["year"],
             "genres": movies[r[1]]["genres"], "rating": r[2]} for r in recent],
    }


POPULARITY_BINS = (20, 50, 150)   # num_ratings cut-points -> 4 bins


def pop_bin(stats, mid):
    n = stats[mid]["num_ratings"]
    return sum(n >= cut for cut in POPULARITY_BINS)


def sample_fillers(unrated, rated_in_slice, stats, need, rng):
    """Pick unrated filler movies whose POPULARITY matches the slice's rated movies.

    Without this, fillers are mostly obscure and the liked movies mostly popular, so
    'pick the famous movies' would win and personalization could not be measured.
    """
    if need <= 0 or not unrated:
        return []
    by_bin = collections.defaultdict(list)
    for mid in unrated:
        by_bin[pop_bin(stats, mid)].append(mid)
    want = collections.Counter(pop_bin(stats, mid) for mid in rated_in_slice)
    total = sum(want.values()) or 1
    picked = []
    for b, cnt in sorted(want.items()):
        k = round(need * cnt / total)
        pool_b = [m for m in by_bin[b] if m not in picked]
        picked += rng.sample(pool_b, min(k, len(pool_b)))
    # top up / trim to exactly `need` (rounding, or a bin ran out of movies)
    if len(picked) > need:
        picked = picked[:need]
    if len(picked) < need:
        rest = [m for m in unrated if m not in set(picked)]
        picked += rng.sample(rest, min(need - len(picked), len(rest)))
    return picked


def build_pool(slice_rows, all_rated, movies, stats, rng):
    """Pool of ~POOL_SIZE movies: the slice's liked movies + known dislikes + unrated fillers."""
    positives = sorted({r[1] for r in slice_rows if r[2] >= LIKED_THRESHOLD and r[1] in stats})
    if len(positives) > MAX_POSITIVES:
        positives = sorted(rng.sample(positives, MAX_POSITIVES))
    known_neg = sorted({r[1] for r in slice_rows if r[2] < LIKED_THRESHOLD and r[1] in stats})
    if len(known_neg) > MAX_KNOWN_NEGATIVES:
        known_neg = sorted(rng.sample(known_neg, MAX_KNOWN_NEGATIVES))
    chosen = set(positives) | set(known_neg)
    unrated = sorted(set(stats) - all_rated - chosen)
    need = max(0, POOL_SIZE - len(chosen))
    fillers = sample_fillers(unrated, positives + known_neg, stats, need, rng)
    pool = []
    for mid in positives + known_neg + fillers:
        m = movies[mid]
        pool.append({
            "movie_id": mid,                       # INTERNAL
            "label": 1 if mid in positives else 0,  # INTERNAL (1 = user liked it later)
            "title": m["title"], "year": m["year"], "genres": m["genres"],
            "avg_rating": stats[mid]["avg_rating"], "num_ratings": stats[mid]["num_ratings"],
            "obscure": stats[mid]["num_ratings"] < OBSCURE_MAX_RATINGS,
        })
    rng.shuffle(pool)      # no positional hint
    return pool


def build_cases(by_user, eval_users, movies, stats, rng):
    order = list(eval_users)
    rng.shuffle(order)     # case numbers are NOT in MovieLens user-id order
    cases = []
    for i, uid in enumerate(order, start=1):
        profile_rows, val_rows, test_rows = split_user(by_user[uid])
        all_rated = {r[1] for r in by_user[uid]}
        for split, history, target in (("validation", profile_rows, val_rows),
                                       ("test", profile_rows + val_rows, test_rows)):
            pool = build_pool(target, all_rated, movies, stats, rng)
            cases.append({
                "case_id": f"case-{i:02d}",
                "split": split,
                "user_id": uid,                    # INTERNAL - never show to a model
                "n_history": len(history),
                "profile": build_profile(history, movies),
                "pool": pool,
                "n_positives": sum(p["label"] for p in pool),
            })
    return cases


def check(cases, by_user):
    """Sanity checks. Raises AssertionError if anything is wrong."""
    for c in cases:
        rows = by_user[c["user_id"]]
        profile_rows, val_rows, test_rows = split_user(rows)
        history = profile_rows if c["split"] == "validation" else profile_rows + val_rows
        target = val_rows if c["split"] == "validation" else test_rows
        hist_ids = {r[1] for r in history}
        pos_ids = {p["movie_id"] for p in c["pool"] if p["label"] == 1}
        pool_ids = [p["movie_id"] for p in c["pool"]]
        assert pos_ids, f"{c['case_id']} {c['split']}: no positives in pool"
        assert not (pos_ids & hist_ids), f"{c['case_id']}: a hidden liked movie is in the history"
        assert not (set(pool_ids) & hist_ids), f"{c['case_id']}: history movie leaked into pool"
        assert len(pool_ids) == len(set(pool_ids)), f"{c['case_id']}: duplicate movie in pool"
        assert max(r[0] for r in history) <= min(r[0] for r in target), \
            f"{c['case_id']}: history is not older than the target slice"
        target_liked = {r[1] for r in target if r[2] >= LIKED_THRESHOLD}
        assert pos_ids <= target_liked, f"{c['case_id']}: positive not liked in target slice"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data-dir", default=os.environ.get("ML_DATA_DIR", os.path.join(HERE, "ml-latest-small")))
    ap.add_argument("--db", default=os.environ.get("CONCIERGE_DB", os.path.join(HERE, "concierge.db")))
    ap.add_argument("--out", default=os.path.join(HERE, "eval_cases.json"))
    ap.add_argument("--show", type=int, default=1, help="which case number to print (default 1)")
    args = ap.parse_args()

    rng = random.Random(SEED)
    movies = read_movies(args.data_dir)
    by_user = read_ratings(args.data_dir)
    eval_users, n_eligible = select_eval_users(by_user, rng)
    print(f"{len(by_user)} users, {n_eligible} eligible, {len(eval_users)} chosen as eval users")

    stats = build_db(args.db, by_user, eval_users, movies)
    print(f"eval_movies: {len(stats)} movies (stats from non-eval users only)")

    cases = build_cases(by_user, eval_users, movies, stats, rng)
    check(cases, by_user)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"seed": SEED, "liked_threshold": LIKED_THRESHOLD, "pool_size": POOL_SIZE,
                   "cases": cases}, f, indent=1)
    print(f"wrote {len(cases)} cases ({len(cases)//2} users x validation+test) to {args.out}")
    print("all sanity checks passed")

    pos = [c["n_positives"] for c in cases if c["split"] == "test"]
    print(f"test pools: {min(pos)}-{max(pos)} liked movies per pool of ~{POOL_SIZE} "
          f"(random baseline precision ~{sum(pos)/len(pos)/POOL_SIZE:.2f})")

    show = f"case-{args.show:02d}"
    for c in cases:
        if c["case_id"] == show and c["split"] == "test":
            print(f"\n=== {show} (test split) - what the model may see ===")
            p = c["profile"]
            print("favorite genres :", ", ".join(p["favorite_genres"]))
            print("genres to avoid :", ", ".join(p["genres_to_avoid"]) or "-")
            print("liked examples  :", "; ".join(p["liked_examples"]))
            print("avg rating given:", p["average_rating_given"])
            print(f"history size    : {c['n_history']} ratings; pool: {len(c['pool'])} movies, "
                  f"{c['n_positives']} of them hidden liked movies")
            print("first 5 pool movies:", "; ".join(
                f"{m['title']} ({m['year']})" for m in c["pool"][:5]))


if __name__ == "__main__":
    main()