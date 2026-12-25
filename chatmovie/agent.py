"""
Non-interactive agent for the evaluation (Step 2).

Same idea as main.py - an LLM with tools, a tool-call loop - but:
  * it starts eval_server.py (not server.py), configured by environment variables
  * model, temperature, seed and prompt style are PARAMETERS, never globals
  * it asks one fixed question, so nothing needs typing
  * it returns the answer plus a trace (tool calls, latency, tokens) for scoring

Run one case from the command line:
    python agent.py --case case-01 --split test --model qwen2.5:3b --temperature 0 --style summary
"""
import argparse
import asyncio
import json
import os
import sys
import time

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from eval_llm import chat_with_stats

HERE = os.path.dirname(os.path.abspath(__file__))
SERVER = os.path.join(HERE, "eval_server.py")

SYSTEM = (
    "You are a movie recommendation assistant. "
    "First call get_taste_profile. Then call list_candidates. "
    "Choose the 10 movies from the candidate list that this user is most likely to enjoy, "
    "best first. Recommend ONLY movies that list_candidates returned. "
    "Reply with exactly 10 lines, numbered 1 to 10, each formatted as: Title (Year). "
    "Write nothing else."
)
USER_TEXT = "Recommend the 10 movies from the list that I am most likely to enjoy."

# DIRECT mode: the HARNESS calls the two tools and pastes their results into one user message, so
# the model needs no tool calling. This measures recommendation quality on its own; the tools mode
# above measures whether a model can fetch the data itself. Results carry mode="direct" / "tools".
DIRECT_SYSTEM = (
    "You are a movie recommendation assistant. You are given a user's taste profile and a list of "
    "candidate movies. Choose the 10 candidates this user is most likely to enjoy, best first. "
    "Recommend ONLY movies from the candidate list."
)
DIRECT_TASK = (
    "Task: choose the 10 movies from the candidate list above that this user would most enjoy, "
    "best first, using the taste profile. Reply with exactly 10 lines, numbered 1 to 10, each "
    "formatted as: Title (Year). Use only titles from the candidate list. Write nothing else."
)

# Prompt v4 = v3 + compact pool text (eval_server.py) + repeated tool calls answered with a short
# "already provided" note (so the long pool is never added to the context twice).
# Prompt v3: small models forget the task after a long tool result, so a reminder is appended as the
# LAST message after every round of tool results. It depends on progress, because a "reply now"
# reminder sent after the FIRST tool made the model skip list_candidates (v2 bug):
#   * a required tool has not been called yet -> tell it which one to call next
#   * all required tools called                 -> restate the answer format
# The same text is used for every model (fair comparison); the model can still ignore it, and
# tool-call accuracy is still scored from what it actually called.
PROMPT_VERSION = "v4"
REQUIRED_TOOLS = ["get_taste_profile", "list_candidates"]
FORMAT_REMINDER = (
    "Reminder of the task: choose the 10 movies from the candidate list this user would most enjoy, "
    "best first, using the taste profile. Do not describe or summarize the data. "
    "Reply now with exactly 10 lines, numbered 1 to 10, each formatted as: Title (Year). "
    "Use only titles from the candidate list. Write nothing else."
)


def reminder_for(called):
    """Text of the reminder to append after a tool round; `called` = names of tools used so far."""
    missing = [t for t in REQUIRED_TOOLS if t not in called]
    if missing:
        return ("You have not called these required tools yet: " + ", ".join(missing) +
                ". Call them now, before you answer.")
    return FORMAT_REMINDER


def to_ollama_tools(mcp_tools):
    """Convert MCP tool definitions to Ollama's format (same as main.py)."""
    tools = []
    for t in mcp_tools:
        props = t.inputSchema.get("properties", {})
        tools.append({"type": "function", "function": {
            "name": t.name,
            "description": t.description or "",
            "parameters": {"type": "object", "properties": props,
                           "required": t.inputSchema.get("required", [])},
        }})
    return tools


def approx_tokens(messages):
    """Rough prompt size (~3 characters per token, on the safe side). Ollama's own per-call prompt
    count leaves out tokens it reuses from its cache, so it understates the real context size."""
    chars = 0
    for m in messages:
        c = m.get("content") if isinstance(m, dict) else getattr(m, "content", "")
        chars += len(c or "")
    return int(chars / 3)


def _text(result):
    return result.content[0].text if result.content else ""


async def run_case(case_id, split, model, temperature=0.0, seed=0, style="summary",
                   profile_case_id=None, num_ctx=4096, max_rounds=8,
                   cases_path=None, chat_fn=chat_with_stats, mode="tools"):
    """Run ONE case. Returns a dict: the answer plus everything needed to score and compare."""
    env = {"EVAL_CASE_ID": case_id, "EVAL_SPLIT": split,
           "EVAL_PROFILE_CASE_ID": profile_case_id or case_id, "EVAL_PROMPT_STYLE": style}
    if cases_path:
        env["EVAL_CASES_PATH"] = cases_path
    params = StdioServerParameters(command=sys.executable, args=[SERVER], env=env)

    run = {"case_id": case_id, "split": split, "model": model, "temperature": temperature,
           "seed": seed, "style": style, "profile_case_id": profile_case_id or case_id, "mode": mode,
           "answer": None, "tool_calls": [], "rounds": 0, "error": None,
           "prompt_version": PROMPT_VERSION, "max_prompt_tokens": 0, "est_ctx_tokens": 0,
           "near_ctx": False, "redundant_calls": 0}
    totals = {"prompt_tokens": 0, "completion_tokens": 0, "total_s": 0.0, "load_s": 0.0,
              "prompt_eval_s": 0.0, "generation_s": 0.0}
    started = time.perf_counter()
    try:
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools = to_ollama_tools((await session.list_tools()).tools)
                if mode == "direct":
                    # harness fetches the data itself; the model gets ONE prompt and no tools
                    fetched = {}
                    for name in REQUIRED_TOOLS:
                        result = await session.call_tool(name, {})
                        fetched[name] = _text(result)
                        run["tool_calls"].append({"name": name, "args": {}, "by": "harness",
                                                  "error": fetched[name] if result.isError else None})
                    user = ("Taste profile of the user (JSON):\n" + fetched["get_taste_profile"] +
                            "\n\n" + fetched["list_candidates"] + "\n\n" + DIRECT_TASK)
                    messages = [{"role": "system", "content": DIRECT_SYSTEM},
                                {"role": "user", "content": user}]
                    run["rounds"] = 1
                    run["est_ctx_tokens"] = approx_tokens(messages)
                    run["near_ctx"] = run["est_ctx_tokens"] >= 0.9 * num_ctx
                    msg, stats = chat_fn(messages, None, model, temperature, seed, num_ctx)
                    for k in totals:
                        totals[k] += stats.get(k, 0)
                    run["max_prompt_tokens"] = stats.get("prompt_tokens", 0)
                    run["answer"] = msg.content
                if mode == "tools":
                    messages = [{"role": "system", "content": SYSTEM},
                                {"role": "user", "content": USER_TEXT}]
                    for _ in range(max_rounds):
                        run["rounds"] += 1
                        msg, stats = chat_fn(messages, tools, model, temperature, seed, num_ctx)
                        for k in totals:
                            totals[k] += stats.get(k, 0)
                        # Ollama silently drops the OLDEST text (the instructions!) when the prompt does not
                        # fit num_ctx, so track an estimate of the real context size (see approx_tokens).
                        run["max_prompt_tokens"] = max(run["max_prompt_tokens"], stats.get("prompt_tokens", 0))
                        run["est_ctx_tokens"] = max(run["est_ctx_tokens"], approx_tokens(messages))
                        run["near_ctx"] = run["est_ctx_tokens"] >= 0.9 * num_ctx
                        messages.append(msg)
                        if not msg.tool_calls:
                            run["answer"] = msg.content
                            break
                        for call in msg.tool_calls:
                            name, args = call.function.name, dict(call.function.arguments)
                            entry = {"name": name, "args": args, "error": None}
                            if any(c["name"] == name for c in run["tool_calls"]):
                                # same tool again: do not run it or paste the long result a second time
                                entry["duplicate"] = True
                                run["redundant_calls"] += 1
                                run["tool_calls"].append(entry)
                                messages.append({"role": "tool", "content":
                                                 f"You already called {name}; its result is above. Do not call it again."})
                                continue
                            try:
                                result = await session.call_tool(name, args)
                                content = _text(result)
                                if result.isError:
                                    entry["error"] = content
                            except Exception as e:             # unknown tool, bad args, ...
                                content = f"error: {e}"
                                entry["error"] = str(e)
                            run["tool_calls"].append(entry)
                            messages.append({"role": "tool", "content": content})
                        messages.append({"role": "user",
                                         "content": reminder_for({c["name"] for c in run["tool_calls"]})})
                    else:
                        run["error"] = "stopped: too many tool-call rounds"
    except Exception as e:
        run["error"] = f"{type(e).__name__}: {e}"

    run["wall_s"] = round(time.perf_counter() - started, 2)
    run.update({k: round(v, 3) if isinstance(v, float) else v for k, v in totals.items()})
    gen = totals["generation_s"]
    run["tokens_per_s"] = round(totals["completion_tokens"] / gen, 2) if gen else None
    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="case-01")
    ap.add_argument("--split", default="test", choices=["validation", "test"])
    ap.add_argument("--model", default="qwen2.5:3b")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--style", default="summary", choices=["summary", "raw", "none"])
    ap.add_argument("--profile-case", default=None, help="serve another case's profile (mismatch control)")
    ap.add_argument("--cases", default=None, help="path to eval_cases.json")
    ap.add_argument("--mode", default="tools", choices=["tools", "direct"],
                    help="tools: model calls the tools; direct: harness supplies the data in the prompt")
    a = ap.parse_args()
    run = asyncio.run(run_case(a.case, a.split, a.model, a.temperature, a.seed, a.style,
                               a.profile_case, cases_path=a.cases, mode=a.mode))
    print(json.dumps(run, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()