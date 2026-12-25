"""
MCP server used ONLY by the evaluation (agent.py starts it, once per run).

It exposes the same kind of tools the live Concierge has, but reads from eval_cases.json
instead of the live database:
    get_taste_profile()  -> the case's taste profile (style set by EVAL_PROMPT_STYLE)
    list_candidates()    -> the ~100 candidate movies for this case (no IDs, no answer labels)

The run is configured through environment variables, so the model-visible tools take NO
arguments and the model can never see or pass a user id / case id:
    EVAL_CASE_ID          e.g. case-01
    EVAL_SPLIT            validation | test
    EVAL_PROFILE_CASE_ID  whose profile to serve (default = same case; set another case for the
                          "mismatched profile" control)
    EVAL_PROMPT_STYLE     summary | raw | none   (none = memory off)
    EVAL_CASES_PATH       path to eval_cases.json (default: next to this file)

Never print to stdout here - stdout carries the MCP protocol. Use stderr for debugging.
"""
import json
import os
import sys

from mcp.server.fastmcp import FastMCP

HERE = os.path.dirname(os.path.abspath(__file__))
CASES_PATH = os.environ.get("EVAL_CASES_PATH", os.path.join(HERE, "eval_cases.json"))
CASE_ID = os.environ["EVAL_CASE_ID"]
SPLIT = os.environ.get("EVAL_SPLIT", "test")
PROFILE_CASE_ID = os.environ.get("EVAL_PROFILE_CASE_ID", CASE_ID)
STYLE = os.environ.get("EVAL_PROMPT_STYLE", "summary")

with open(CASES_PATH, encoding="utf-8") as f:
    _cases = {(c["case_id"], c["split"]): c for c in json.load(f)["cases"]}

CASE = _cases[(CASE_ID, SPLIT)]
PROFILE_CASE = _cases[(PROFILE_CASE_ID, SPLIT)]

mcp = FastMCP("concierge-eval")


@mcp.tool()
def get_taste_profile() -> dict:
    """Get the user's taste profile (favorite genres, genres to avoid, movies they liked,
    average rating they give)."""
    p = PROFILE_CASE["profile"]
    if STYLE == "none":
        return {"profile": "No taste profile is available for this user."}
    if STYLE == "raw":
        return {"recent_ratings": p["recent_ratings"],
                "average_rating_given": p["average_rating_given"],
                "rating_scale": p["rating_scale"]}
    return {k: p[k] for k in ("favorite_genres", "genres_to_avoid", "liked_examples",
                              "disliked_examples", "average_rating_given", "rating_scale")}


def format_pool(pool):
    """Compact plain text, one movie per line, far fewer tokens than a JSON list of dicts
    (a long prompt is slow and, past num_ctx, silently cuts off the instructions)."""
    lines = []
    for m in pool:
        year = f" ({m['year']})" if m.get("year") else ""
        lines.append(f"{m['title']}{year} | {', '.join(m['genres'])} | {m['avg_rating']}")
    return ("Candidate movies, one per line as: Title (Year) | genres | average rating 0-10. "
            "Choose ONLY from these.\n" + "\n".join(lines))


@mcp.tool()
def list_candidates() -> str:
    """List the candidate movies to choose from. Only recommend movies that this tool returns.
    Call it once; the list is long."""
    return format_pool(CASE["pool"])


if __name__ == "__main__":
    mcp.run()