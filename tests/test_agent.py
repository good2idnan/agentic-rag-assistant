"""Agent-loop tests with a scripted fake LLM — no API key or network needed."""

import json
from types import SimpleNamespace

from app.agent import AgenticRAG


class FakeStore:
    """Minimal stand-in for VectorStore."""

    def search(self, query, top_k=None):
        return [
            {
                "text": f"Relevant passage about {query}.",
                "source": "handbook.pdf",
                "page": 3,
                "score": 0.91,
            }
        ]

    def list_sources(self):
        return [{"source": "handbook.pdf", "chunks": 12}]

    def count(self):
        return 12


def tool_call(name, arguments, call_id="call_1"):
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=json.dumps(arguments)),
    )


class ScriptedLLM:
    """Returns a queued sequence of fake chat-completion messages."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def chat(self, messages, tools=None):
        self.calls.append({"messages": list(messages), "tools": tools})
        return self.script.pop(0)


def test_agent_searches_then_answers():
    llm = ScriptedLLM(
        [
            SimpleNamespace(
                content=None,
                tool_calls=[tool_call("search_documents", {"query": "vacation policy"})],
            ),
            SimpleNamespace(
                content="Employees get 20 days [handbook.pdf, p. 3].",
                tool_calls=None,
            ),
        ]
    )
    agent = AgenticRAG(llm=llm, store=FakeStore(), max_steps=5)
    result = agent.run("How many vacation days do employees get?")

    assert "20 days" in result.answer
    assert [s.tool for s in result.steps] == ["search_documents"]
    assert result.sources == [{"source": "handbook.pdf", "page": 3}]
    # Tool result was fed back into the second LLM call.
    tool_msgs = [m for m in llm.calls[1]["messages"] if m.get("role") == "tool"]
    assert len(tool_msgs) == 1
    assert "handbook.pdf" in tool_msgs[0]["content"]


def test_agent_can_run_multiple_searches():
    llm = ScriptedLLM(
        [
            SimpleNamespace(
                content=None,
                tool_calls=[tool_call("search_documents", {"query": "pricing"}, "c1")],
            ),
            SimpleNamespace(
                content=None,
                tool_calls=[tool_call("search_documents", {"query": "refunds"}, "c2")],
            ),
            SimpleNamespace(content="Combined answer.", tool_calls=None),
        ]
    )
    agent = AgenticRAG(llm=llm, store=FakeStore(), max_steps=5)
    result = agent.run("What are the pricing and refund policies?")

    assert result.answer == "Combined answer."
    assert [s.arguments["query"] for s in result.steps] == ["pricing", "refunds"]


def test_agent_stops_at_step_budget_and_forces_answer():
    looping = SimpleNamespace(
        content=None,
        tool_calls=[tool_call("search_documents", {"query": "loop"})],
    )
    llm = ScriptedLLM(
        [looping, looping, SimpleNamespace(content="Forced final.", tool_calls=None)]
    )
    agent = AgenticRAG(llm=llm, store=FakeStore(), max_steps=2)
    result = agent.run("question")

    assert result.answer == "Forced final."
    assert len(result.steps) == 2
    # The forced-final call must not offer tools again.
    assert llm.calls[-1]["tools"] is None


def test_unknown_tool_is_reported_not_crashed():
    llm = ScriptedLLM(
        [
            SimpleNamespace(
                content=None, tool_calls=[tool_call("delete_everything", {})]
            ),
            SimpleNamespace(content="ok", tool_calls=None),
        ]
    )
    agent = AgenticRAG(llm=llm, store=FakeStore(), max_steps=3)
    result = agent.run("q")
    assert result.answer == "ok"
    assert result.steps[0].result_preview.startswith("Unknown tool")
