"""Command-line interface for the Agentic RAG Assistant.

Usage:
    python cli.py ingest path/to/file.pdf [more files...]
    python cli.py ask "What does the report say about X?"
    python cli.py chat
    python cli.py sources
"""

import argparse
import sys

from app.agent import AgenticRAG
from app.ingestion import build_chunks
from app.vectorstore import VectorStore


def cmd_ingest(paths: list[str]) -> None:
    store = VectorStore()
    for path in paths:
        chunks = build_chunks(path)
        added = store.add_chunks(chunks)
        print(f"[+] {path}: {added} chunks indexed")
    print(f"Total chunks in store: {store.count()}")


def cmd_sources() -> None:
    store = VectorStore()
    docs = store.list_sources()
    if not docs:
        print("Knowledge base is empty. Run: python cli.py ingest <file>")
        return
    for doc in docs:
        print(f"- {doc['source']} ({doc['chunks']} chunks)")


def _print_result(result) -> None:
    for step in result.steps:
        print(f"  [agent] {step.tool}({step.arguments})")
    print(f"\n{result.answer}\n")


def cmd_ask(question: str) -> None:
    agent = AgenticRAG()
    _print_result(agent.run(question))


def cmd_chat() -> None:
    agent = AgenticRAG()
    history: list[dict] = []
    print("Agentic RAG chat — type 'exit' to quit.\n")
    while True:
        try:
            question = input("you > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question or question.lower() in {"exit", "quit"}:
            break
        result = agent.run(question, history=history)
        _print_result(result)
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": result.answer})


def main() -> None:
    parser = argparse.ArgumentParser(description="Agentic RAG Assistant CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Index one or more documents")
    p_ingest.add_argument("paths", nargs="+")

    p_ask = sub.add_parser("ask", help="Ask a single question")
    p_ask.add_argument("question")

    sub.add_parser("chat", help="Interactive chat session")
    sub.add_parser("sources", help="List ingested documents")

    args = parser.parse_args()
    try:
        if args.command == "ingest":
            cmd_ingest(args.paths)
        elif args.command == "ask":
            cmd_ask(args.question)
        elif args.command == "chat":
            cmd_chat()
        elif args.command == "sources":
            cmd_sources()
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
