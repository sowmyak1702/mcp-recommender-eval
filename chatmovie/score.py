"""
Scorer (Step 4): turns results.jsonl into numbers.

    python score.py --results results.jsonl
    python score.py --results results.jsonl --split test --out summary.md --csv scores.csv

What it does
  * parses each model's answer text into titles (numbered lines, bold markdown, "(Year)" and trailing
    descriptions are all tolerated) and matches them to the case's pool
  * classes every title as: in the pool / in MovieLens but off the pool / not in MovieLens (hallucinated)
  * scores precision@10, recall@10, F1, hit rate, NDCG@10, plus valid-output rate and tool-call accuracy
  * scores baselines on the SAME cases: random, most popular, top rated, and an item-based
    collaborative-filtering recommender (needs the ml-latest-small folder)
  * reports the personalization lift (profile vs no profile) and the mismatched-profile drop,
    paired by case, with bootstrap 95% confidence intervals
Standard library only.
"""
import argparse
import collections
import csv
import json
import math
import os
import random
import re
import statistics
import unicodedata

import eval_data

HERE = os.path.dirname(os.path.abspath(__file__))
K = 10
REQUIRED_TOOLS = {"get_taste_profile", "list_candidates"}
METRICS = ["p10", "r10", "f1", "hit", "ndcg", "obscure_recall"]


# ---------------------------------------------------------------- title handling ----------
def norm_title(t):
    """Normalize a title so 'Matrix, The (1999)' and 'The Matrix' compare equal."""
    t = unicodedata.normalize("NFKD", t)
    t = "".join(c for c in t if not unicodedata.combining(c))
    stripped = re.sub(r"\([^)]*\)", " ", t).strip()
    t = stripped or t
    m = re.match(r"^(.*?),\s*(the|a|an)\s*$", t, re.I)
    if m:
        t = f"{m.group(2)} {m.group(1)}"
    t = t.lower().replace("&", " and ")
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


# An answer item is a line that carries a "(YYYY)" year, with or without a list number ("1. Alien (1979)",
# "Alien (1979)", "- Alien (1979)"). Commentary and metadata lines ("- Genres: Comedy", "- Rating: 5.56")
# have no "(YYYY)", so they are never counted as picks and cannot inflate the item count.
YEAR = re.compile(r"\((\d{4})\)")
LEAD = re.compile(r"^\s*(?:\d{1,2}\s*[\.\)]\s+|[-*\u2022]\s+)?")
TITLE_LABEL = re.compile(r"^(?:title|movie)\s*:\s*", re.I)


def parse_answer(text):
    """Returns (items, found). items = [{'title_part', 'year'}] in answer order."""
    items = []
    for line in (text or "").splitlines():
        s = re.sub(r"\*+|`+", "", LEAD.sub("", line, count=1)).strip()
        ym = YEAR.search(s)
        if not ym:
            continue
        title_part = TITLE_LABEL.sub("", s[:ym.start()].strip())
        title_part = re.sub(r"\s*[-\u2013\u2014:]\s*$", "", title_part).strip()
        if title_part:
            items.append({"title_part": title_part, "year": int(ym.group(1))})
    return items, bool(items)


class PoolIndex:
    def __init__(self, pool, db_titles):
        self.by_norm = collections.defaultdict(list)
        for p in pool:
            self.by_norm[norm_title(p["title"])].append(p)
        self.prefixes = sorted(self.by_norm, key=len, reverse=True)
        self.db_titles = db_titles          # set of normalized MovieLens titles, or None

    def match(self, item):
        nt = norm_title(item["title_part"])
        if not nt:
            return "hallucinated", None
        cands = self.by_norm.get(nt)
        if not cands:                       # model added a description after the title
            for pt in self.prefixes:
                if nt.startswith(pt + " "):
                    cands = self.by_norm[pt]
                    break
        if cands:
            if item["year"] is not None and len(cands) > 1:
                for p in cands:
                    if p["year"] == item["year"]:
                        return "pool", p
            return "pool", cands[0]
        if self.db_titles is None:
            return "unmatched", None
        return ("offpool" if nt in self.db_titles else "hallucinated"), None

    def scan(self, text):
        """Fallback for answers with no numbered lines: pool titles found in the text, in order."""
        nt = " " + norm_title(text.replace("\n", " ")) + " "
        found = []
        for key in self.prefixes:
            pos = nt.find(" " + key + " ")
            if pos >= 0:
                found.append((pos, self.by_norm[key][0]))
        found.sort(key=lambda x: x[0])
        return [p for _, p in found]


# ---------------------------------------------------------------- metrics ------------------
def metrics_from_relevance(rels, n_pos, obscure_hits, n_obscure_pos):
    """rels: list (length <= K) of 0/1 relevance in rank order; missing slots count as misses."""
    hits = sum(rels[:K])
    p = hits / K
    r = hits / n_pos if n_pos else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    dcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(rels[:K]))
    idcg = sum(1 / math.log2(i + 2) for i in range(min(n_pos, K)))
    return {"p10": p, "r10": r, "f1": f1, "hit": 1.0 if hits else 0.0,
            "ndcg": dcg / idcg if idcg else 0.0,
            "obscure_recall": (obscure_hits / n_obscure_pos) if n_obscure_pos else None}


def score_ranked(ranked_pool_items, pool):
    """Metrics for a ranked list of pool entries (used by baselines)."""
    n_pos = sum(p["label"] for p in pool)
    obs_pos = [p for p in pool if p["label"] and p["obscure"]]
    top = ranked_pool_items[:K]
    return metrics_from_relevance([p["label"] for p in top], n_pos,
                                  sum(1 for p in top if p["label"] and p["obscure"]), len(obs_pos))


def score_run(run, case, db_titles):
    pool = case["pool"]
    idx = PoolIndex(pool, db_titles)
    items, numbered = parse_answer(run.get("answer") or "")
    matches = []
    if numbered:
        for it in items[:K]:
            matches.append(idx.match(it))
    else:
        matches = [("pool", p) for p in idx.scan(run.get("answer") or "")[:K]]
    # duplicates are detected for EVERY kind of pick: pool movies by movie id, anything else by its
    # normalized title (a model that pads its list by repeating a title must not count as valid)
    titles = [norm_title(it["title_part"]) for it in items[:K]] if numbered else []
    seen, rels, kinds, obscure_hits = set(), [], collections.Counter(), 0
    for i, (kind, p) in enumerate(matches):
        if kind == "pool":
            key = ("movie", p["movie_id"])
        else:
            key = ("title", titles[i]) if i < len(titles) and titles[i] else None
        if key is not None and key in seen:
            kinds["duplicate"] += 1
            rels.append(0)
            continue
        if key is not None:
            seen.add(key)
        kinds[kind] += 1
        if kind == "pool":
            rels.append(p["label"])
            if p["label"] and p["obscure"]:
                obscure_hits += 1
        else:
            rels.append(0)
    n_pos = sum(p["label"] for p in pool)
    n_obs = sum(1 for p in pool if p["label"] and p["obscure"])
    m = metrics_from_relevance(rels, n_pos, obscure_hits, n_obs)
    n_items = max(1, len(matches))
    names = {c["name"] for c in run.get("tool_calls", [])}
    errs = [c for c in run.get("tool_calls", []) if c.get("error")]
    # strict: exactly K numbered lines in the whole answer (15 or 5 lines = invalid), no duplicates
    m.update({
        "valid": 1.0 if (numbered and len(items) == K and kinds["duplicate"] == 0) else 0.0,
        "halluc": kinds["hallucinated"] / n_items,
        "offpool": kinds["offpool"] / n_items,
        # direct mode: the harness fetched the data, so tool-calling is not measured
        "tool_ok": None if run.get("mode") == "direct" else (1.0 if (REQUIRED_TOOLS <= names and not errs) else 0.0),
        "tokens_per_s": run.get("tokens_per_s"), "wall_s": run.get("wall_s"),
        "completion_tokens": run.get("completion_tokens"),
    })
    return m


# ---------------------------------------------------------------- baselines ----------------
def build_cf(by_user, eval_users):
    """Item -> set of NON-eval users who liked it (rating >= 4)."""
    liked = collections.defaultdict(set)
    for uid, rows in by_user.items():
        if uid in eval_users:
            continue
        for _, mid, rating in rows:
            if rating >= eval_data.LIKED_THRESHOLD:
                liked[mid].add(uid)
    return liked


def cf_rank(case, by_user, liked_by):
    rows = by_user[case["user_id"]]
    prof, val, _ = eval_data.split_user(rows)
    history = prof if case["split"] == "validation" else prof + val
    hist_liked = [r[1] for r in history if r[2] >= eval_data.LIKED_THRESHOLD][-50:]

    def score(mid):
        a = liked_by.get(mid, ())
        if not a:
            return 0.0
        total = 0.0
        for h in hist_liked:
            b = liked_by.get(h, ())
            if b:
                total += len(a & b) / math.sqrt(len(a) * len(b))
        return total
    return sorted(case["pool"], key=lambda p: (-score(p["movie_id"]), -p["num_ratings"], p["title"]))


def baseline_scores(case, by_user, liked_by, rng):
    pool = case["pool"]
    out = {}
    out["popular"] = score_ranked(sorted(pool, key=lambda p: (-p["num_ratings"], p["title"])), pool)
    out["top_rated"] = score_ranked(sorted(pool, key=lambda p: (-p["avg_rating"], -p["num_ratings"], p["title"])), pool)
    draws = []
    for _ in range(200):
        draws.append(score_ranked(rng.sample(pool, len(pool)), pool))
    out["random"] = {k: (statistics.mean(d[k] for d in draws if d[k] is not None)
                         if any(d[k] is not None for d in draws) else None) for k in METRICS}
    if by_user is not None:
        out["cf_item_knn"] = score_ranked(cf_rank(case, by_user, liked_by), pool)
    return out


# ---------------------------------------------------------------- aggregation --------------
def boot_ci(values, rng, n=1000):
    values = [v for v in values if v is not None]
    if not values:
        return None, None, None
    mean = statistics.mean(values)
    if len(values) < 2:
        return mean, mean, mean
    means = sorted(statistics.mean(rng.choices(values, k=len(values))) for _ in range(n))
    return mean, means[int(0.025 * n)], means[int(0.975 * n) - 1]


def fmt(ci, digits=3):
    mean, lo, hi = ci
    if mean is None:
        return "-"
    return f"{mean:.{digits}f} [{lo:.{digits}f}-{hi:.{digits}f}]"


def per_case_mean(rows, metric):
    """rows: list of (case_id, metrics dict) -> {case_id: mean over repeats}."""
    by_case = collections.defaultdict(list)
    for cid, m in rows:
        if m.get(metric) is not None:
            by_case[cid].append(m[metric])
    return {cid: statistics.mean(v) for cid, v in by_case.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--results", default=os.path.join(HERE, "results.jsonl"))
    ap.add_argument("--cases", default=os.path.join(HERE, "eval_cases.json"))
    ap.add_argument("--data-dir", default=os.path.join(HERE, "ml-latest-small"))
    ap.add_argument("--split", default=None, choices=["validation", "test"])
    ap.add_argument("--out", default=None, help="also write the report to this markdown file")
    ap.add_argument("--csv", default=None, help="write every scored run to this CSV")
    args = ap.parse_args()
    rng = random.Random(0)

    with open(args.cases, encoding="utf-8") as f:
        cases = {(c["case_id"], c["split"]): c for c in json.load(f)["cases"]}
    runs = []
    with open(args.results, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                runs.append(json.loads(line))
    splits = [args.split] if args.split else sorted({r["split"] for r in runs})

    by_user = db_titles = None
    have_data = os.path.exists(os.path.join(args.data_dir, "ratings.csv"))
    if have_data:
        by_user = eval_data.read_ratings(args.data_dir)
        db_titles = {norm_title(m["title"]) for m in eval_data.read_movies(args.data_dir).values()}
    else:
        print("note: ml-latest-small not found -> no CF baseline, and off-pool vs hallucinated are not separated")

    report, csv_rows = [], []
    for split in splits:
        split_runs = [r for r in runs if r["split"] == split]
        if not split_runs:
            continue
        eval_users = {c["user_id"] for (cid, s), c in cases.items() if s == split}
        liked_by = build_cf(by_user, eval_users) if by_user else None

        systems = collections.defaultdict(list)       # system key -> [(case_id, metrics)]
        errors = collections.Counter()
        for r in split_runs:
            key = (r["model"], r["temperature"], r["style"], r["profile_case_id"] != r["case_id"],
                   r.get("mode", "tools"))
            if r.get("error") or r.get("answer") is None:
                errors[key] += 1
                continue
            m = score_run(r, cases[(r["case_id"], split)], db_titles)
            systems[key].append((r["case_id"], m))
            csv_rows.append({"split": split, "model": r["model"], "temperature": r["temperature"],
                             "seed": r["seed"], "style": r["style"], "mismatch": key[3], "mode": key[4],
                             "case_id": r["case_id"], **{k: v for k, v in m.items()}})
        case_ids = sorted({cid for rows in systems.values() for cid, _ in rows})
        for name in ("random", "popular", "top_rated", "cf_item_knn"):
            rows = []
            for cid in case_ids:
                b = baseline_scores(cases[(cid, split)], by_user, liked_by, rng)
                if name in b:
                    rows.append((cid, {**b[name], "valid": None, "halluc": None, "offpool": None,
                                       "tool_ok": None, "tokens_per_s": None, "wall_s": None,
                                       "completion_tokens": None}))
            if rows:
                systems[("baseline", None, name, False, "-")] = rows

        report.append(f"## {split} split  ({len(case_ids)} cases)\n")
        report.append("| system | P@10 | R@10 | F1 | hit rate | NDCG@10 | obscure recall | valid out | halluc | off-pool | tool ok | tok/s | s/run | errors |")
        report.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")

        def line(label, rows, err):
            def col(metric, digits=3):
                return fmt(boot_ci(list(per_case_mean(rows, metric).values()), rng), digits)

            def avg(metric, digits=2):
                v = [m[metric] for _, m in rows if m.get(metric) is not None]
                return f"{statistics.mean(v):.{digits}f}" if v else "-"
            return (f"| {label} | {col('p10')} | {col('r10')} | {col('f1')} | {col('hit')} | {col('ndcg')} | "
                    f"{col('obscure_recall')} | {avg('valid')} | {avg('halluc')} | {avg('offpool')} | "
                    f"{avg('tool_ok')} | {avg('tokens_per_s', 1)} | {avg('wall_s', 0)} | {err} |")

        def sort_key(item):
            k, rows = item
            return (k[0] == "baseline", -statistics.mean(per_case_mean(rows, "p10").values() or [0]))
        for key, rows in sorted(systems.items(), key=sort_key):
            model, temp, style, mismatch, mode = key
            if model == "baseline":
                label = f"baseline: {style}"
            else:
                label = f"{model} [{mode}] t={temp} {style}{' (MISMATCHED profile)' if mismatch else ''}"
            report.append(line(label, rows, errors.get(key, 0)))
        report.append("\n(each cell: mean over cases, repeats averaged first; [95% bootstrap CI over cases])\n")

        # personalization lift and mismatched-profile drop, paired by case
        report.append(f"### {split}: does the profile help? (P@10, paired by case)\n")
        report.append("| model | temp | profile minus no-profile | profile minus mismatched-profile |")
        report.append("|---|---|---|---|")
        combos = sorted({(k[0], k[1], k[4]) for k in systems if k[0] != "baseline"})
        for model, temp, mode in combos:
            def pc(style, mismatch):
                return per_case_mean(systems.get((model, temp, style, mismatch, mode), []), "p10")
            summ = pc("summary", False)

            def diff(other):
                common = sorted(set(summ) & set(other))
                return fmt(boot_ci([summ[c] - other[c] for c in common], rng)) if common else "n/a"
            report.append(f"| {model} [{mode}] | {temp} | {diff(pc('none', False))} | {diff(pc('summary', True))} |")
        report.append("\n(positive lift = the profile helps; an interval that includes 0 means no clear effect)\n")

    text = "\n".join(report)
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    if args.csv and csv_rows:
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            w.writeheader()
            w.writerows(csv_rows)


if __name__ == "__main__":
    main()