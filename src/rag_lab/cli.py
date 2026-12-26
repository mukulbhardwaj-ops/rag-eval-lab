"""Command line: rebuild the corpus, evaluate, write the report, or ask a question."""

import argparse
import json
from pathlib import Path

from rag_lab.answer import answer_question
from rag_lab.corpus import build_corpus, save_corpus
from rag_lab.evaluate import evaluate_answers, evaluate_retrieval, load_questions
from rag_lab.ollama import Ollama
from rag_lab.pipeline import CORPUS, DEFAULT_RETRIEVER, build_retrievers, load_chunks
from rag_lab.report import render
from rag_lab.retrieve import rank_documents

QUESTIONS = Path("eval/questions.yaml")
ANSWERED = ("bm25_plain", "dense", "hybrid")


def evaluate(args: argparse.Namespace) -> None:
    ollama, chunks = Ollama(), load_chunks()
    retrievers = build_retrievers(chunks, ollama)
    questions = load_questions(QUESTIONS, args.split)
    results = {
        "split": args.split,
        "chat_model": ollama.chat_model,
        "embed_model": ollama.embed_model,
        "top_k": args.top_k,
        "retrieval": {n: evaluate_retrieval(r, chunks, questions) for n, r in retrievers.items()},
        "answers": {},
    }
    out = Path(f"results/{args.split}.json")
    out.parent.mkdir(exist_ok=True)
    for name in () if args.retrieval_only else ANSWERED:
        print(f"== {name}")
        results["answers"][name] = evaluate_answers(
            ollama, retrievers[name], chunks, questions, args.top_k, log=print
        )
        out.write_text(json.dumps(results, indent=1))  # keep what is done if a later run fails
    out.write_text(json.dumps(results, indent=1))
    print(f"Wrote {out}")
    if results["answers"]:
        report = out.with_suffix(".md")
        report.write_text(render(results))
        print(f"Wrote {report}")


def ask(args: argparse.Namespace) -> None:
    ollama, chunks = Ollama(), load_chunks()
    retriever = build_retrievers(chunks, ollama)[DEFAULT_RETRIEVER]
    answer = answer_question(
        ollama, args.question, rank_documents(retriever, chunks, args.question, 5)
    )
    print(answer.text if answer.answerable else "The documentation does not answer that.")
    for source in answer.citations:
        print(f"  source: {source}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="raglab", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("corpus", help="rebuild the corpus from your Python version")
    run = commands.add_parser("eval", help="evaluate retrieval and answers")
    run.add_argument("--split", choices=("dev", "test"), default="dev")
    run.add_argument("--top-k", type=int, default=5)
    run.add_argument("--retrieval-only", action="store_true")
    question = commands.add_parser("ask", help="ask one question")
    question.add_argument("question")
    args = parser.parse_args()

    if args.command == "corpus":
        documents = build_corpus()
        save_corpus(documents, CORPUS)
        print(f"Wrote {len(documents)} documents to {CORPUS}")
    elif args.command == "eval":
        evaluate(args)
    else:
        ask(args)


if __name__ == "__main__":
    main()
