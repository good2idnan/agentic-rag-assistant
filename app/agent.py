"""Agentic RAG loop.

Instead of a fixed retrieve-then-answer pipeline, the LLM decides
*when* and *how often* to call tools: it can reformulate queries,
search multiple times for multi-part questions, inspect which
documents exist, and only then compose a grounded, cited answer.

The full tool-call trace is captured so the UI can show exactly
what the agent did — useful for debugging and for demos.
"""

import json
from dataclasses import dataclass, field

from app import config
from app.llm import LLMClient
from app.vectorstore import VectorStore

SYSTEM_PROMPT = """\
You are a document research assistant. Answer questions using ONLY \
information retrieved from the ingested documents via your tools.

Rules:
1. Always call search_documents before answering a factual question. \
Reformulate the user's question into a good search query. For multi-part \
questions, run one search per sub-question.
2. If the first search returns weak or irrelevant results, try again with \
different wording (synonyms, more specific terms) before giving up.
3. Cite every claim with its source in the form [source, p. page].
4. If the documents do not contain the answer, say so explicitly — never \
invent information.
5. Keep answers concise and structured.
"""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_documents",
            "description": (
                "Semantic search over the ingested document chunks. "
                "Returns the most relevant passages with source and page."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query. Use specific, keyword-rich phrasing.",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of passages to return (default 5).",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_sources",
            "description": "List the documents currently in the knowledge base.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


@dataclass
class AgentStep:
    tool: str
    arguments: dict
    result_preview: str


@dataclass
class AgentResult:
    answer: str
    steps: list[AgentStep] = field(default_factory=list)
    sources: list[dict] = field(default_factory=list)


class AgenticRAG:
    def __init__(
        self,
        llm: LLMClient | None = None,
        store: VectorStore | None = None,
        max_steps: int | None = None,
    ):
        self.llm = llm or LLMClient()
        self.store = store or VectorStore()
        self.max_steps = max_steps or config.MAX_AGENT_STEPS

    def run(self, question: str, history: list[dict] | None = None) -> AgentResult:
        messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": question})

        steps: list[AgentStep] = []
        sources: list[dict] = []

        for _ in range(self.max_steps):
            message = self.llm.chat(messages, tools=TOOLS)

            if not getattr(message, "tool_calls", None):
                return AgentResult(
                    answer=message.content or "", steps=steps, sources=sources
                )

            messages.append(
                {
                    "role": "assistant",
                    "content": message.content,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in message.tool_calls
                    ],
                }
            )

            for tool_call in message.tool_calls:
                name = tool_call.function.name
                try:
                    args = json.loads(tool_call.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}

                result = self._execute_tool(name, args, sources)
                steps.append(
                    AgentStep(tool=name, arguments=args, result_preview=result[:200])
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": result,
                    }
                )

        # Step budget exhausted: force a final answer without tools.
        messages.append(
            {
                "role": "user",
                "content": "Give your final answer now using the information gathered so far.",
            }
        )
        message = self.llm.chat(messages)
        return AgentResult(answer=message.content or "", steps=steps, sources=sources)

    def _execute_tool(self, name: str, args: dict, sources: list[dict]) -> str:
        if name == "search_documents":
            hits = self.store.search(
                args.get("query", ""), top_k=args.get("top_k")
            )
            if not hits:
                return "No results. The knowledge base may be empty or the query too narrow."
            for hit in hits:
                ref = {"source": hit["source"], "page": hit["page"]}
                if ref not in sources:
                    sources.append(ref)
            return "\n\n".join(
                f"[{h['source']}, p. {h['page']}] (score {h['score']})\n{h['text']}"
                for h in hits
            )

        if name == "list_sources":
            docs = self.store.list_sources()
            if not docs:
                return "The knowledge base is empty. Ingest documents first."
            return "\n".join(f"- {d['source']} ({d['chunks']} chunks)" for d in docs)

        return f"Unknown tool: {name}"
