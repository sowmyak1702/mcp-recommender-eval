import json
import sys
import score
  
results_file = sys.argv[1] if len(sys.argv) > 1 else "resultsv4.jsonl"
cases = {(c["case_id"], c["split"]): c for c in json.load(open("eval_cases.json"))["cases"]}

for line in open(results_file):
      r = json.loads(line)
      pool = cases[(r["case_id"], r["split"])]["pool"]
      index = score.PoolIndex(pool, None)
      items, _ = score.parse_answer(r["answer"])
      print(r["case_id"], r["model"], "picks:", len(items))
      for i in items:
          kind, p = index.match(i)
          label = ("LIKED" if p["label"] else "in pool") if kind == "pool" else "NOT IN POOL"
          print("   ", i["title_part"], "->", label)
      print()