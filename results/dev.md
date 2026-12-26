# Results

Split: **dev**. Chat model: `qwen3:4b`. Embedding model: `nomic-embed-text`. Passages per answer: 5.

## Retrieval (16 answerable questions)

| Retriever | Hit@1 | Hit@5 | Hit@5 keyword | Hit@5 paraphrase | MRR@10 | Hit@5 vs baseline (95% interval) | Median search time |
|---|---|---|---|---|---|---|---|
| `bm25_plain` | 38% | **56%** | 100% | 30% | 0.45 | baseline | 0.1 ms |
| `bm25_code_aware` | 44% | **56%** | 100% | 30% | 0.49 | +0% (+0% to +0%) | 0.1 ms |
| `dense` | 62% | **88%** | 100% | 80% | 0.72 | +31% (+12% to +56%) | 22.6 ms |
| `hybrid` | 50% | **81%** | 100% | 70% | 0.61 | +25% (+6% to +50%) | 36.6 ms |

## Answers

| Retriever | Correct and cited | keyword | paraphrase | unanswerable | Invented citations | Median time |
|---|---|---|---|---|---|---|
| `bm25_plain` | **65%** (13/20) | 6/6 | 3/10 | 4/4 | 0 | 21.3s |
| `dense` | **90%** (18/20) | 6/6 | 8/10 | 4/4 | 0 | 26.5s |
| `hybrid` | **85%** (17/20) | 6/6 | 7/10 | 4/4 | 0 | 24.0s |

## What the model did after each search

Answerable questions only. A search counts as found when a correct document is in the passages given to the model.

| Retriever | Found: correct and cited | Missed | …declined (safe) | …guessed wrong | …named the right function anyway |
|---|---|---|---|---|---|
| `bm25_plain` | 9/9 | 7 | 3 | 4 | 0 |
| `dense` | 14/14 | 2 | 1 | 1 | 0 |
| `hybrid` | 13/13 | 3 | 3 | 0 | 0 |

## Where answers failed

- `bm25_plain`: missed_and_guessed ×4, missed_and_declined ×3
- `dense`: missed_and_guessed ×1, missed_and_declined ×1
- `hybrid`: missed_and_declined ×3

## Every question

Retriever columns show the rank of the first correct document (– = not in top 10).

| Id | Question | bm25_plain | bm25_code_aware | dense | hybrid | answer: bm25_plain | answer: dense | answer: hybrid |
|---|---|---|---|---|---|---|---|---|
| d01 | What does Path.touch do when the file is not there yet? | 1 | 1 | 1 | 1 | ✅ | ✅ | ✅ |
| d02 | How does functools.lru_cache behave when maxsize is None? | 1 | 1 | 1 | 1 | ✅ | ✅ | ✅ |
| d03 | What does json.dumps do with the indent argument? | 2 | 1 | 1 | 1 | ✅ | ✅ | ✅ |
| d04 | What does heapq.nlargest return? | 1 | 1 | 1 | 1 | ✅ | ✅ | ✅ |
| d05 | What does nbytes control in secrets.token_hex? | 1 | 1 | 1 | 1 | ✅ | ✅ | ✅ |
| d06 | What does copy.deepcopy do? | 1 | 1 | 1 | 1 | ✅ | ✅ | ✅ |
| d07 | How do I delete a folder and everything inside it? | – | – | – | 5 | missed_and_guessed | missed_and_guessed | ✅ |
| d08 | I want to find the spelling closest to what the user typed from a list of valid words. | – | – | 1 | 9 | missed_and_declined | ✅ | missed_and_declined |
| d09 | How can I count how often each item occurs in a list? | – | – | 2 | 2 | missed_and_guessed | ✅ | ✅ |
| d10 | How do I check whether a year has 366 days? | – | – | 4 | 9 | missed_and_declined | ✅ | missed_and_declined |
| d11 | Run several coroutines at the same time and collect all of their results. | 1 | 1 | 1 | 1 | ✅ | ✅ | ✅ |
| d12 | Remove the shared indentation from a multi-line string. | – | 8 | 1 | 2 | missed_and_guessed | ✅ | ✅ |
| d13 | How do I read a password from the terminal without showing it on screen? | 2 | 2 | 1 | 1 | ✅ | ✅ | ✅ |
| d14 | Convert a dictionary of parameters into the part of a web address after the question mark. | – | – | 2 | 5 | missed_and_declined | ✅ | ✅ |
| d15 | Where in a sorted list should a new value go so the list stays sorted? | 5 | 5 | 5 | 5 | ✅ | ✅ | ✅ |
| d16 | How do I split a big list into fixed-size chunks? | – | – | – | – | missed_and_guessed | missed_and_declined | missed_and_declined |
| d17 | How do I create a DataFrame from a CSV file in pandas? | – | – | – | – | ✅ | ✅ | ✅ |
| d18 | How do I define a route with a path parameter in Flask? | – | – | – | – | ✅ | ✅ | ✅ |
| d19 | How do I centre a div with CSS? | – | – | – | – | ✅ | ✅ | ✅ |
| d20 | Which learning rate should I use to fine-tune a transformer in PyTorch? | – | – | – | – | ✅ | ✅ | ✅ |
