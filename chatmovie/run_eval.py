"""
Runner (Step 3/5): runs agent.run_case for many (model, case, temperature, repeat, style) combinations
and appends one JSON line per run to a results file. It is RESUMABLE: run it again and it skips
everything already in the file, so you can stop it (Ctrl+C) and continue another night.

Examples (from the project folder, venv active, Ollama running):
    # how long will the full thing take?  (no model is run)
    python run_eval.py --models qwen2.5:3b,llama3.2:3b --dry-run

    # smoke test: 3 runs only
    python run_eval.py --models qwen2.5:3b --limit 3

    # tune on the VALIDATION split first (default); the TEST split is only for the final numbers
    python run_eval.py --models qwen2.5:3b,llama3.2:3b,phi4-mini --styles summary,none --mismatch
    python run_eval.py --split test --models qwen2.5:3b,llama3.2:3b,phi4-mini --styles summary,none --mismatch

Conventions: temperature 0 is run once (output is nearly deterministic); any other temperature
is repeated --repeats times with seeds 0,1,2,...  Models run one at a time and are unloaded
before the next one starts (8 GB RAM).
"""
import argparse
import asyncio
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def load_case_ids(cases_path, split):
    with open(cases_path, encoding="utf-8") as f:
        cases = json.load(f)["cases"]
    return sorted({c["case_id"] for c in cases if c["split"] == split})


def run_key(r):
    return (r["model"], r["case_id"], r["split"], round(float(r["temperature"]), 3),
            int(r["seed"]), r["style"], r["profile_case_id"], r.get("mode", "tools"))


def build_plan(case_ids, split, models, temps, repeats, styles, mismatch, mode="tools"):
    """List of run descriptions. Models are the OUTER loop so each model loads only once."""
    plan = []
    for model in models:
        for idx, cid in enumerate(case_ids):
            for style in styles:
                for t in temps:
                    for rep in range(1 if t == 0 else repeats):
                        plan.append({"model": model, "case_id": cid, "split": split,
                                     "temperature": t, "seed": rep, "style": style,
                                     "profile_case_id": cid, "mode": mode})
            if mismatch:       # control: serve ANOTHER user's profile for the same pool
                other = case_ids[(idx + 1) % len(case_ids)]
                plan.append({"model": model, "case_id": cid, "split": split,
                             "temperature": 0.0, "seed": 0, "style": "summary",
                             "profile_case_id": other, "mode": mode})
    return plan


def already_done(out_path, retry_errors):
    done = set()
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if retry_errors and (r.get("error") or r.get("answer") is None):
                    continue
                done.add(run_key(r))
    return done


async def execute(todo, args):
    from agent import run_case              # imported here so --dry-run needs no packages
    from eval_llm import unload_model
    current, started, total = None, time.time(), len(todo)
    with open(args.out, "a", encoding="utf-8") as f:
        for i, item in enumerate(todo, start=1):
            if item["model"] != current:
                if current:
                    unload_model(current)
                current = item["model"]
                print(f"\n=== model: {current} ===")
            run = await run_case(item["case_id"], item["split"], item["model"],
                                 item["temperature"], item["seed"], item["style"],
                                 item["profile_case_id"], num_ctx=args.num_ctx,
                                 cases_path=args.cases, mode=item["mode"])
            f.write(json.dumps(run, ensure_ascii=False) + "\n")
            f.flush()
            elapsed = time.time() - started
            eta_min = elapsed / i * (total - i) / 60
            status = "ERROR " + run["error"] if run["error"] else f"{run['wall_s']}s"
            print(f"[{i}/{total}] {item['case_id']} {item['split']} t={item['temperature']} "
                  f"seed={item['seed']} {item['style']} [{item['mode']}]"
                  f"{' mismatch->' + item['profile_case_id'] if item['profile_case_id'] != item['case_id'] else ''}"
                  f"  {status}   (about {eta_min:.0f} min left)")
    if current:
        unload_model(current)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--cases", default=os.path.join(HERE, "eval_cases.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "results.jsonl"))
    ap.add_argument("--split", default="validation", choices=["validation", "test"])
    ap.add_argument("--models", default="qwen2.5:3b", help="comma-separated Ollama model names")
    ap.add_argument("--temps", default="0,0.7", help="comma-separated temperatures")
    ap.add_argument("--repeats", type=int, default=3, help="repeats for temperatures above 0")
    ap.add_argument("--styles", default="summary", help="comma-separated: summary,raw,none")
    ap.add_argument("--mismatch", action="store_true", help="add the mismatched-profile control runs")
    ap.add_argument("--n-cases", type=int, default=30, help="use the first N cases (by id)")
    ap.add_argument("--num-ctx", type=int, default=4096)
    ap.add_argument("--mode", default="tools", choices=["tools", "direct"],
                    help="tools: the model calls the tools; direct: the harness puts the data in the prompt")
    ap.add_argument("--limit", type=int, default=None, help="only run the first N pending runs")
    ap.add_argument("--retry-errors", action="store_true", help="re-run runs that failed before")
    ap.add_argument("--est-seconds", type=float, default=55.0, help="seconds per run, for --dry-run")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    temps = [float(t) for t in args.temps.split(",") if t.strip()]
    styles = [s.strip() for s in args.styles.split(",") if s.strip()]
    case_ids = load_case_ids(args.cases, args.split)[:args.n_cases]

    plan = build_plan(case_ids, args.split, models, temps, args.repeats, styles, args.mismatch, args.mode)
    done = already_done(args.out, args.retry_errors)
    todo = [p for p in plan if run_key(p) not in done]
    if args.limit is not None:
        todo = todo[:args.limit]

    print(f"split={args.split}  cases={len(case_ids)}  models={models}  temps={temps}  "
          f"repeats={args.repeats}  styles={styles}  mismatch={args.mismatch}  mode={args.mode}")
    print(f"planned runs: {len(plan)}   already done: {len(plan) - len([p for p in plan if run_key(p) not in done])}"
          f"   to run now: {len(todo)}")
    print(f"estimated time at {args.est_seconds:.0f}s per run: {len(todo) * args.est_seconds / 3600:.1f} hours")
    if args.dry_run or not todo:
        return
    if args.split == "test":
        print("NOTE: this is the TEST split - use it for the final numbers only, not for tuning prompts.")
    try:
        asyncio.run(execute(todo, args))
    except KeyboardInterrupt:
        print("\nstopped - run the same command again to resume.")


if __name__ == "__main__":
    main()