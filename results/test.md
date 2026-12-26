# Results

Split: **test**. Chat model: `qwen3:4b`. Embedding model: `nomic-embed-text`. Passages per answer: 5.

## Retrieval (40 answerable questions)

| Retriever | Hit@1 | Hit@5 | Hit@5 keyword | Hit@5 paraphrase | MRR@10 | Hit@5 vs baseline (95% interval) | Median search time |
|---|---|---|---|---|---|---|---|
| `bm25_plain` | 32% | **40%** | 79% | 19% | 0.37 | baseline | 0.1 ms |
| `bm25_code_aware` | 35% | **42%** | 79% | 23% | 0.40 | +2% (+0% to +8%) | 0.2 ms |
| `dense` | 48% | **62%** | 100% | 42% | 0.53 | +22% (+8% to +38%) | 26.4 ms |
| `hybrid` | 40% | **52%** | 93% | 31% | 0.45 | +12% (+2% to +22%) | 40.8 ms |

## Answers

| Retriever | Correct and cited | keyword | paraphrase | unanswerable | Invented citations | Median time |
|---|---|---|---|---|---|---|
| `bm25_plain` | **50%** (24/48) | 11/14 | 5/26 | 8/8 | 0 | 13.9s |
| `dense` | **69%** (33/48) | 14/14 | 11/26 | 8/8 | 0 | 14.1s |
| `hybrid` | **60%** (29/48) | 13/14 | 8/26 | 8/8 | 0 | 10.4s |

## What the model did after each search

Answerable questions only. A search counts as found when a correct document is in the passages given to the model.

| Retriever | Found: correct and cited | Missed | …declined (safe) | …guessed wrong | …named the right function anyway |
|---|---|---|---|---|---|
| `bm25_plain` | 16/16 | 24 | 12 | 6 | 6 |
| `dense` | 25/25 | 15 | 2 | 7 | 6 |
| `hybrid` | 21/21 | 19 | 4 | 8 | 7 |

## Where answers failed

- `bm25_plain`: missed_and_declined ×12, missed_but_named_it ×6, missed_and_guessed ×6
- `dense`: missed_and_guessed ×7, missed_but_named_it ×6, missed_and_declined ×2
- `hybrid`: missed_and_guessed ×8, missed_but_named_it ×7, missed_and_declined ×4

## Every question

Retriever columns show the rank of the first correct document (– = not in top 10).

| Id | Question | bm25_plain | bm25_code_aware | dense | hybrid | answer: bm25_plain | answer: dense | answer: hybrid |
|---|---|---|---|---|---|---|---|---|
| t01 | What does the exist_ok argument of os.makedirs do? | 1 | 1 | 1 | 1 | ✅ | ✅ | ✅ |
| t02 | What does subprocess.run return? | 6 | – | 3 | 7 | missed_but_named_it | ✅ | missed_but_named_it |
| t03 | What does shutil.copy2 copy besides the file data? | 1 | 1 | 1 | 1 | ✅ | ✅ | ✅ |
| t04 | What are rel_tol and abs_tol in math.isclose? | 1 | 1 | 1 | 1 | ✅ | ✅ | ✅ |
| t05 | What does the return_exceptions flag change in asyncio.gather? | 1 | 1 | 1 | 1 | ✅ | ✅ | ✅ |
| t06 | What happens when I call logging.basicConfig a second time? | – | 8 | 1 | 4 | missed_and_declined | ✅ | ✅ |
| t07 | What does the frozen option of dataclasses.dataclass do? | 6 | 9 | 3 | 4 | missed_but_named_it | ✅ | ✅ |
| t08 | What does Path.with_suffix do if the path has no suffix? | 1 | 1 | 1 | 1 | ✅ | ✅ | ✅ |
| t09 | What does statistics.quantiles return for n=4? | 2 | 2 | 1 | 2 | ✅ | ✅ | ✅ |
| t10 | What should I use instead of Path.unlink when the path is a directory? | 1 | 1 | 1 | 1 | ✅ | ✅ | ✅ |
| t11 | What does the function limit_denominator do? | 1 | 1 | 1 | 1 | ✅ | ✅ | ✅ |
| t12 | What does move_to_end do in an OrderedDict? | 1 | 1 | 1 | 1 | ✅ | ✅ | ✅ |
| t13 | What does check_output do when the command exits with a non-zero code? | 3 | 1 | 1 | 1 | ✅ | ✅ | ✅ |
| t14 | What is html.escape for and what does its quote flag do? | 1 | 1 | 1 | 1 | ✅ | ✅ | ✅ |
| t15 | Which function lets me compare two secret tokens without leaking information through how long it takes? | – | 6 | 1 | 2 | missed_and_guessed | ✅ | ✅ |
| t16 | How can I ignore a particular error without writing try and except? | – | – | – | – | missed_and_declined | missed_and_guessed | missed_and_guessed |
| t17 | How do I find out how much free space is left on my drive? | 1 | 1 | 1 | 1 | ✅ | ✅ | ✅ |
| t18 | How do I check whether a program such as git is installed and where it lives? | – | – | – | – | missed_and_declined | missed_but_named_it | missed_and_declined |
| t19 | Give me neighbouring pairs from a sequence, like first and second, then second and third. | – | – | – | – | missed_and_declined | missed_but_named_it | missed_but_named_it |
| t20 | How do I turn a date written as text into a date object using a format pattern? | – | – | 6 | – | missed_but_named_it | missed_but_named_it | missed_but_named_it |
| t21 | What tells me how many days a given month has? | 1 | 1 | 1 | 1 | ✅ | ✅ | ✅ |
| t22 | I need a scratch folder that deletes itself when I am done. | – | – | – | – | missed_and_declined | missed_but_named_it | missed_and_guessed |
| t23 | Run a slow blocking function without freezing my async program. | – | – | – | – | missed_but_named_it | missed_but_named_it | missed_but_named_it |
| t24 | Give up on an async operation if it takes too long. | – | 2 | 1 | 1 | missed_and_declined | ✅ | ✅ |
| t25 | Which timer should I use to measure how fast my code runs? | – | – | 4 | – | missed_and_declined | ✅ | missed_and_guessed |
| t26 | Merge several files that are already in order into one ordered stream without loading them all. | 1 | 1 | 1 | 1 | ✅ | ✅ | ✅ |
| t27 | How do I make a user-supplied string safe to put in a terminal command? | – | – | – | – | missed_and_guessed | missed_and_declined | missed_and_declined |
| t28 | Show the differences between two versions of a text file like git does. | – | – | – | – | missed_and_guessed | missed_and_guessed | missed_but_named_it |
| t29 | Get a copy of an immutable record with one value changed. | – | – | – | – | missed_and_declined | missed_and_guessed | missed_and_guessed |
| t30 | How do I search all subfolders for files ending in .py? | 8 | 9 | – | 6 | missed_and_guessed | missed_but_named_it | missed_and_guessed |
| t31 | How do I measure whether two lists of numbers rise and fall together? | 9 | 9 | – | – | missed_and_declined | missed_and_declined | missed_but_named_it |
| t32 | Every possible pick of 3 items from a group where order does not matter. | – | – | – | – | missed_and_guessed | missed_and_guessed | missed_and_guessed |
| t33 | Make a dictionary that starts missing keys with an empty list. | – | – | – | – | missed_and_guessed | missed_and_guessed | missed_and_guessed |
| t34 | Get the running total after each number in a list. | – | – | 3 | – | missed_and_declined | ✅ | missed_and_declined |
| t35 | Fill in some arguments of a function now and the rest later. | – | – | – | – | missed_but_named_it | missed_and_guessed | missed_and_guessed |
| t36 | Record an error together with its stack trace in my application log. | – | – | 2 | – | missed_but_named_it | ✅ | missed_but_named_it |
| t37 | Temporarily swap a real object for a fake one inside a unit test. | – | – | 1 | 1 | missed_and_declined | ✅ | ✅ |
| t38 | Work out which delimiter a spreadsheet export uses. | 3 | 4 | – | 4 | ✅ | missed_and_guessed | ✅ |
| t39 | Generate an unguessable string for a password reset link. | – | – | 3 | – | missed_and_declined | ✅ | missed_and_declined |
| t40 | Shorten a long sentence so it fits in a narrow space and ends with dots. | 1 | 1 | 1 | 1 | ✅ | ✅ | ✅ |
| t41 | How do I train a random forest in scikit-learn? | – | – | – | – | ✅ | ✅ | ✅ |
| t42 | How do I send a POST request with the requests library? | – | – | – | – | ✅ | ✅ | ✅ |
| t43 | How do I write a Dockerfile for a Node.js app? | – | – | – | – | ✅ | ✅ | ✅ |
| t44 | How do I join two tables in PostgreSQL? | – | – | – | – | ✅ | ✅ | ✅ |
| t45 | How do I set the colour of a bar chart in matplotlib? | – | – | – | – | ✅ | ✅ | ✅ |
| t46 | How do I undo the last commit in Git? | – | – | – | – | ✅ | ✅ | ✅ |
| t47 | How do I manage state in a React component? | – | – | – | – | ✅ | ✅ | ✅ |
| t48 | What is the GST rate on laptops in India? | – | – | – | – | ✅ | ✅ | ✅ |
