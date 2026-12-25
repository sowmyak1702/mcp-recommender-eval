import csv, os, re, sqlite3

DB_PATH = "concierge.db"
DATA_DIR = "ml-latest-small"

def load_movies():
      """One-time import: builds a movies table with average ratings (on a 0-10 scale)."""
      totals = {}                                   # movie_id -> [sum, count]
      with open(os.path.join(DATA_DIR, "ratings.csv"), newline="", encoding="utf-8") as f:
          for row in csv.DictReader(f):
              t = totals.setdefault(int(row["movieId"]), [0.0, 0])
              t[0] += float(row["rating"])
              t[1] += 1

      conn = sqlite3.connect(DB_PATH)
      conn.execute("DROP TABLE IF EXISTS movies")   # only this table; your profiles stay safe
      conn.execute("""CREATE TABLE movies (
          movie_id INTEGER PRIMARY KEY, title TEXT, year INTEGER,
          genres TEXT, avg_rating REAL, num_ratings INTEGER)""")

      with open(os.path.join(DATA_DIR, "movies.csv"), newline="", encoding="utf-8") as f:
          for row in csv.DictReader(f):
              mid = int(row["movieId"])
              if mid not in totals:
                  continue
              total, count = totals[mid]
              m = re.search(r"\((\d{4})\)\s*$", row["title"])
              year = int(m.group(1)) if m else None
              title = re.sub(r"\s*\(\d{4}\)\s*$", "", row["title"])
              conn.execute("INSERT INTO movies VALUES (?,?,?,?,?,?)",
                           (mid, title, year, row["genres"], round(total / count * 2, 2), count))
      conn.commit()
      conn.close()

def search_movies(genre=None, min_rating=6.5, limit=5, min_votes=50):
      """Return up to limit real movies filtered by genre and minimum rating (0-10)."""
      sql = "SELECT movie_id, title, year, avg_rating, genres FROM movies WHERE num_ratings >= ? AND avg_rating >= ?"
      args = [min_votes, min_rating]
      if genre:
          sql += " AND genres LIKE ?"
          args.append(f"%{genre}%")
      sql += " ORDER BY num_ratings DESC LIMIT ?"
      args.append(limit)

      conn = sqlite3.connect(DB_PATH)
      rows = conn.execute(sql, args).fetchall()
      conn.close()
      return [{"id": r[0], "title": r[1], "year": r[2], "rating": r[3], "genres": r[4]} for r in rows]

if __name__ == "__main__":
      load_movies()
      for m in search_movies("Drama", 7.5):
          print(m["title"], m["year"], m["rating"], m["genres"])