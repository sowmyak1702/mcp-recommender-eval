from mcp.server.fastmcp import FastMCP
import db
mcp=FastMCP("memory")

import movies

@mcp.tool()
def search_movies(genre: str = "", min_rating: float = 6.5, limit: int = 5) -> dict:
      """Find real movies from the movie database.
      genre: one of Action, Adventure, Animation, Children, Comedy, Crime, Documentary,
      Drama, Fantasy, Film-Noir, Horror, Musical, Mystery, Romance, Sci-Fi, Thriller,
      War, Western. Leave empty for any genre.
      min_rating: minimum average rating from 0 to 10.
      Only recommend movies that this tool returns."""
      min_rating = max(0.0, min(10.0, min_rating))   # guardrail: clamp the model's values
      limit = max(1, min(10, limit))
      results = movies.search_movies(genre or None, min_rating, limit)
      return {"movies": results}

@mcp.tool()
def get_taste_profile(user_id:str)-> dict:
    """get user's taste profile (genres, moods, rating threshold, history)."""
    return db.get_profile(user_id)


@mcp.tool()
def update_taste_profile(user_id: str, liked_genres: list[str] = [],
                           disliked_genres: list[str] = [], liked_moods: list[str] = [],
                           min_rating: float = -1) -> dict:
      """Update the user's taste profile when they state a preference.
      liked_genres / disliked_genres: genre names such as drama, comedy, sci-fi, horror.
      liked_moods: moods such as cozy, upbeat, dark.
      min_rating: minimum movie rating 0-10; leave at -1 to keep the current value.
      Only changes what is given; everything else stays."""
      try:
          profile = db.merge_profile(
              user_id, liked_genres, disliked_genres, liked_moods,
              None if min_rating < 0 else min_rating,
          )
          return {"status": "saved", "profile": profile}
      except ValueError as e:
          return {"status": "error", "message": str(e)}

if __name__=="__main__":
    db.init_db()
    mcp.run()
    