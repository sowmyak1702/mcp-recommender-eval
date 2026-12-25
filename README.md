# mcp-recommender-eval
Given a user's rating history, can a small LLM running locally with Ollama recommend movies the user liked later, and
can it fetch that data itself through tools (MCP)? This project measures that on MovieLens data, CPU-only, at no API
cost.

The main goal is to understand what controls a model's behaviour in a tool-using application: how it reads the request,
decides whether to call a tool, fetches the data, and on what basis it produces its answer. Small local models are used
because they are free, laptop-friendly and make failures easy to see and repeat. The aim is understanding that carries
over to real use cases, not a ranking of small models.

We vary one condition at a time and measure what changes:
  - Model, and temperature (0 vs 0.7, repeated)
  - Prompt style: summarized profile, raw ratings, or no profile
  - Profile condition: own, none, or another user's
  - Mode: the model calls tools itself, or the data is in the prompt

We measure precision@10, recall@10, F1, hit rate, NDCG@10, valid-output rate, hallucination rate, tool-call accuracy and
speed, against random, popular, top-rated and item-kNN baselines.