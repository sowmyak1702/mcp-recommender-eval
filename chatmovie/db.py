import sqlite3
import json
from datetime import datetime
from copy import deepcopy
import movies

DB_PATH = "concierge.db"

# A brand-new user starts with this empty taste profile
DEFAULT_PROFILE = {
    "preferred_genres": {},       # e.g. {"drama": 0.8}
    "preferred_moods": {},        # e.g. {"cozy": 0.9}
    "disliked_genres": {},        # e.g. {"horror": 0.1}
    "min_rating": 6.0,
    "recent_recommendations": []
}


def init_db():
    """Create the profile table if it doesn't exist yet."""


    conn = sqlite3.connect(DB_PATH)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS profile (
            user_id TEXT PRIMARY KEY,
            data TEXT,
            updated_at TEXT
        )
    """)

    conn.commit()
    conn.close()

VALID_GENRES = {
      "action", "adventure", "animation", "children", "comedy", "crime", "documentary",
      "drama", "fantasy", "film-noir", "horror", "musical", "mystery", "romance",
      "sci-fi", "thriller", "war", "western",
  }

def merge_profile(user_id, liked_genres=(), disliked_genres=(), liked_moods=(),
                    min_rating=None, step=0.2):
      """Nudge the saved profile instead of replacing it. Rejects unknown genres."""
      p = get_profile(user_id)

      for g in (x.strip().lower() for x in liked_genres):
          if g not in VALID_GENRES:
              raise ValueError(f"Unknown genre: {g}")
          p["preferred_genres"][g] = round(min(1.0, p["preferred_genres"].get(g, 0.5) + step), 2)
          p["disliked_genres"].pop(g, None)

      for g in (x.strip().lower() for x in disliked_genres):
          if g not in VALID_GENRES:
              raise ValueError(f"Unknown genre: {g}")
          p["disliked_genres"][g] = round(min(1.0, p["disliked_genres"].get(g, 0.5) + step), 2)
          p["preferred_genres"].pop(g, None)

      for m in (x.strip().lower() for x in liked_moods):
          p["preferred_moods"][m] = round(min(1.0, p["preferred_moods"].get(m, 0.5) + step), 2)

      if min_rating is not None:
          p["min_rating"] = max(0.0, min(10.0, float(min_rating)))

      save_profile(user_id, p)
      return p
def get_profile(user_id):
    """Return the user's taste profile as a dict (or a fresh default)."""

    conn = sqlite3.connect(DB_PATH)

    row = conn.execute(
        "SELECT data FROM profile WHERE user_id = ?",
        (user_id,)
    ).fetchone()

    conn.close()

    if row is None:
        # New user → return a completely independent default profile
        return deepcopy(DEFAULT_PROFILE)

    # Stored JSON text → Python dict
    return json.loads(row[0])


def save_profile(user_id, profile):
    """Save (insert or update) the user's taste profile."""

    conn = sqlite3.connect(DB_PATH)

    conn.execute(
        """
        INSERT INTO profile (user_id, data, updated_at)
        VALUES (?, ?, ?)
        ON CONFLICT(user_id) DO UPDATE SET
            data = excluded.data,
            updated_at = excluded.updated_at
        """,
        (
            user_id,
            json.dumps(profile),
            datetime.now().isoformat()
        )
    )

    conn.commit()
    conn.close()


# Quick test — runs only when you do python db.py directly
if __name__ == "__main__":
    init_db()
    movies.load_movies()
    print("DB ready ✅")

    save_profile("sowmya", {
        "preferred_genres": {"drama": 0.8},
        "preferred_moods": {"cozy": 0.9},
        "disliked_genres": {"horror": 0.1},
        "min_rating": 6.5,
        "recent_recommendations": []
    })

    print("Saved profile ✅")

    profile = get_profile("sowmya")
    print("Loaded profile:", profile)