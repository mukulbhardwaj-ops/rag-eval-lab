# rag-eval-lab

[![tests](https://github.com/mukulbhardwaj-ops/rag-eval-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/mukulbhardwaj-ops/rag-eval-lab/actions/workflows/tests.yml)

Question answering over Python's standard library documentation, with cited sources. When an answer
is wrong, the evaluation says **which stage failed: the search or the model**.

Most RAG demos show a few good answers. This project measures search and answers separately, on 68
questions, and compares four search methods.

## Results

48 test questions, answered by `qwen3:4b` on a laptop. "Correct" means the right function *and* a
citation of the right document.

| Search method | Right document in top 5 | Correct answers | Names the function (14) | Describes the need (26) | Not in the docs (8) |
|---|---|---|---|---|---|
| Keyword (BM25) | 40% | 24/48 (50%) | 11 | 5 | 8 |
| Hybrid | 52% | 29/48 (60%) | 13 | 8 | 8 |
| **Dense (embeddings)** | **62%** | **33/48 (69%)** | 14 | 11 | 8 |

Dense search beat keyword search: +22 points in the top 5 (95% interval +8 to +38), and p = 0.012 on
the answers (exact McNemar test). The gap between dense and hybrid is too small to call.
[Full report](results/test.md).

1. **Every failure started in search.** When dense search found the right document, the answer was
   marked correct 25 times out of 25. When it didn't, the answer was never correct with a proper
   source. Better search is the first thing to work on, before a bigger model.
2. **Saying "I don't know" worked only on easy cases.** The model declined all 8 questions on topics
   such as React or Git. When dense search missed on a question about Python, it declined only 2 of
   15 and answered the rest anyway. Testing only off-topic questions would have hidden this.
3. **A valid citation is not evidence.** No answer cited a passage number that didn't exist. But in 6
   of those 15 misses, the model named a function from its training and cited an unrelated passage.
   One was `os.path.which()`, which does not exist. The real function is `shutil.which()`.
4. **The dev questions were too optimistic.** Dense search found the right document for 88% of the 16
   answerable dev questions, but only 62% of the 40 in the test set.

Two next steps follow from this: check in code that the cited passage really mentions the function in
the answer, declining if it doesn't, and improve search with a reranker or by rewriting the question.

## How it works

```mermaid
flowchart TB
    Q[Question] --> R["Search 2,012 docstrings"]
    R -- "top 5 passages" --> M[Model]
    M --> A["Answer with citations, or 'not in the docs'"]
    A --> E["Evaluation: correct, or the stage that failed"]
```

- **Documents.** 2,012 docstrings from Python 3.12, saved in the repository so results can be repeated.
- **Search methods.** BM25 keyword search written from scratch, with two ways of splitting text into
  words; dense search with `nomic-embed-text` embeddings; and a hybrid that merges the two rankings
  (reciprocal rank fusion).
- **Answers.** `qwen3:4b` replies in a fixed JSON format with an answer and passage numbers. Code
  checks that every cited passage exists. The model can also say the passages don't contain the answer.
- **Questions.** Keyword questions name the function. Paraphrase questions describe the need without
  naming it. Unanswerable questions have no answer in the documents.
- **No peeking.** Settings were chosen on 20 dev questions. The results above come from 48 separate
  test questions.

### What each failure label means

| Label | Meaning | What to improve |
|---|---|---|
| `missed_and_declined` | Search missed, and the model said it couldn't answer | Search |
| `missed_and_guessed` | Search missed, and the model gave a wrong answer | Search, then the prompt |
| `missed_but_named_it` | Search missed, but the answer names the right function, from training or a related page | Search, then citation checks |
| `declined_with_evidence` | The model had the right passage but said it couldn't answer | Prompt or model |
| `wrong_answer` | The model had the right passage and still got it wrong | Prompt or model |
| `uncited_or_wrong_source` | The model had the right passage but cited another one | Prompt or model |
| `should_have_declined` | It answered something the documents don't cover | Prompt or model |

## Run it

You need Python 3.12+ and [Ollama](https://ollama.com).

```bash
git clone https://github.com/mukulbhardwaj-ops/rag-eval-lab
cd rag-eval-lab
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                                   # no model needed

ollama pull nomic-embed-text && ollama pull qwen3:4b    # 2.8 GB, with Ollama running
raglab ask "How do I delete a folder and everything in it?"
raglab eval --split test --retrieval-only               # search only, quick
raglab eval --split test                                # with answers, about 35 minutes on an 8 GB Mac
```

### Web API

```bash
uvicorn --factory rag_lab.api:create_app
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "How do I delete a folder and everything in it?"}'
```

The reply contains the answer, the cited documents and the passages that were searched. `/search`
returns only the passages. Interactive documentation is at `localhost:8000/docs`.

There is also a `Dockerfile`. The container expects Ollama on the host machine; set `OLLAMA_URL` to
use another address.

## Limits

- **The answer check is simple.** It looks for the right function name or a short pattern, so it makes
  mistakes. Reading every dense answer, and every failure of the other two methods, gives a slightly
  different picture: one dense answer should fail (t09, which gives the wrong number of cut points),
  and three hybrid answers citing a closely related page should pass (t02, t28, t31). That puts both
  at 32/48.
- **The failure labels were renamed after the test answers were read**, because the first version blamed
  the model for some search failures. No score changed.
- **One small model, one run, 68 questions written by one person.** Treat the percentages as rough.
- **Only docstrings are searched**, not the full Python documentation. Some needs are described there in
  very different words, which makes the paraphrase questions hard.
- The Docker image is built in CI, but it has not been run with a model.

## Project layout

| Path | Contents |
|---|---|
| `src/rag_lab/retrieve.py` | BM25, dense and hybrid search |
| `src/rag_lab/answer.py` | Prompt, citations and declining |
| `src/rag_lab/evaluate.py` | Metrics and failure labels |
| `src/rag_lab/api.py` | FastAPI service |
| `eval/questions.yaml` | The 68 questions and their correct documents |
| `results/` | Reports and every saved answer |

The code is under the MIT licence. The docstrings in `corpus/` belong to the Python Software Foundation
and are included under [its licence](corpus/LICENSE-PYTHON.txt).
