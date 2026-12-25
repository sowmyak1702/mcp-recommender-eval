"""
Ollama chat wrapper for the evaluation. Unlike llm_adapter.chat (which returns only the
message), this returns the message AND the timing / token statistics Ollama reports, and it
lets the harness set temperature, seed and context size per run.

llm_adapter.py is left untouched - the live Concierge keeps using it.
"""
import ollama

NS = 1e9   # Ollama reports durations in nanoseconds


def chat_with_stats(messages, tools, model, temperature=0.0, seed=0, num_ctx=4096, keep_alive="5m"):
    """Return (message, stats). `stats` has token counts and seconds for THIS call."""
    resp = ollama.chat(
        model=model, messages=messages, tools=tools, keep_alive=keep_alive,
        options={"temperature": temperature, "seed": seed, "num_ctx": num_ctx},
    )
    g = lambda name: getattr(resp, name, None) or 0
    stats = {
        "prompt_tokens": g("prompt_eval_count"),
        "completion_tokens": g("eval_count"),
        "total_s": g("total_duration") / NS,
        "load_s": g("load_duration") / NS,
        "prompt_eval_s": g("prompt_eval_duration") / NS,   # reading the prompt (proxy for time to first token)
        "generation_s": g("eval_duration") / NS,           # writing the answer
    }
    return resp.message, stats


def unload_model(model):
    """Free the model's memory (call when switching to the next model - important on 8 GB RAM)."""
    try:
        ollama.generate(model=model, prompt="", keep_alive=0)
    except Exception:
        pass