"""
Module 2 Bridge Project - LangGraph

Build an agent that searches the web, decides whether what it found is good
enough, and then does ONE OF TWO different things.

    question
       |
    plan_query    (LLM)   turn the question into a good search query
       |
    run_search    (TOOL)  a real web call - no model in this node at all
       |
    assess        (LLM)   is this evidence good enough to answer honestly?
       |
       +--- ENOUGH -----> write_answer   answer, and cite the source URLs
       |
       +--- NOT_ENOUGH -> report_gap     do NOT answer. say what is missing.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Literal, TypedDict

from dotenv import find_dotenv, load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from search_tools import NO_RESULTS, SEARCH_UNAVAILABLE, web_search  # noqa: E402


# ---------------------------------------------------------------------------
# LOAD ENVIRONMENT VARIABLES
# ---------------------------------------------------------------------------
load_dotenv()
load_dotenv(find_dotenv(usecwd=True))

api_key = os.environ.get("OPENROUTER_API_KEY")
base_url = os.environ.get(
    "OPENROUTER_BASE_URL",
    "https://openrouter.ai/api/v1"
)

if not api_key:
    raise RuntimeError(
        "OPENROUTER_API_KEY not found.\n"
        "Create a file named .env in the project folder containing:\n"
        "    OPENROUTER_API_KEY=sk-or-...\n"
        "then run this script again."
    )


# ---------------------------------------------------------------------------
# TODO 1 - MODEL CLIENT
# ---------------------------------------------------------------------------
llm = ChatOpenAI(
    model="openai/gpt-4o-mini",
    temperature=0,
    base_url=base_url,
    api_key=api_key,
)


# ---------------------------------------------------------------------------
# STATE
# ---------------------------------------------------------------------------
class DeskState(TypedDict):
    question: str
    query: str
    evidence: str
    verdict: str
    reasoning: str
    output: str
    route_taken: str


# ---------------------------------------------------------------------------
# NODE 1 - PLAN QUERY
# ---------------------------------------------------------------------------
def plan_query(state: DeskState) -> DeskState:
    """Turn the user's question into one short search query."""

    prompt = f"""
Turn the following question or claim into ONE very short web search query.

Rules:
- Return only the query.
- Do not answer the question.
- Do not explain anything.
- Prefer the main named entity when possible.
- For claims about a company, person, product, or organization,
  avoid copying the whole claim into the search query.
- Keep the query short.

Examples:
Claim: Tesla produces electric vehicles
Query: Tesla

Claim: Python was created by Guido van Rossum
Query: Python

Question:
{state["question"]}
"""

    response = llm.invoke(prompt)
    state["query"] = response.content.strip()

    return state


# ---------------------------------------------------------------------------
# NODE 2 - RUN SEARCH
# ---------------------------------------------------------------------------
def run_search(state: DeskState) -> DeskState:
    """Call the real web-search tool. No LLM is used here."""

    state["evidence"] = web_search(state["query"])

    return state


# ---------------------------------------------------------------------------
# NODE 3 - ASSESS EVIDENCE
# ---------------------------------------------------------------------------
def assess(state: DeskState) -> DeskState:
    """Decide whether the evidence is good enough to answer honestly."""

    # Handle SEARCH_UNAVAILABLE separately.
    if state["evidence"] == SEARCH_UNAVAILABLE:
        state["verdict"] = "NOT_ENOUGH"
        state["reasoning"] = (
            "The search service was unavailable, so the evidence "
            "could not be checked."
        )
        return state

    # Handle NO_RESULTS separately.
    if state["evidence"] == NO_RESULTS:
        state["verdict"] = "NOT_ENOUGH"
        state["reasoning"] = (
            "The search ran successfully, but it returned no useful evidence."
        )
        return state

    prompt = f"""
You are evaluating whether the evidence below is sufficient to answer
the user's question honestly.

QUESTION:
{state["question"]}

EVIDENCE:
{state["evidence"]}

Decide whether the evidence is strong enough to answer the question.

Rules:
- Use only the evidence shown above.
- Do not use outside knowledge.
- If the evidence does not directly support the answer, choose NOT_ENOUGH.
- If important parts of the question are missing, choose NOT_ENOUGH.
- Give 1 to 3 short bullet points explaining your reasoning.
- On the final line write exactly one of these:

ENOUGH
NOT_ENOUGH
"""

    response = llm.invoke(prompt)

    raw_reasoning = response.content.strip()

    state["reasoning"] = raw_reasoning
    state["verdict"] = read_verdict(raw_reasoning)

    return state


# ---------------------------------------------------------------------------
# READ VERDICT
# ---------------------------------------------------------------------------
def read_verdict(raw: str) -> str:
    """
    Extract ENOUGH or NOT_ENOUGH safely from the model response.

    Important:
    NOT_ENOUGH contains the word ENOUGH,
    so we must check NOT_ENOUGH first.
    """

    lines = [line.strip() for line in raw.splitlines() if line.strip()]

    if not lines:
        return "NOT_ENOUGH"

    last_line = lines[-1].upper()

    if "NOT_ENOUGH" in last_line:
        return "NOT_ENOUGH"

    if "ENOUGH" in last_line:
        return "ENOUGH"

    # Safe fallback:
    # if we cannot understand the verdict,
    # do not allow the agent to answer.
    return "NOT_ENOUGH"


# ---------------------------------------------------------------------------
# ROUTER
# ---------------------------------------------------------------------------
def choose_next(
    state: DeskState
) -> Literal["write_answer", "report_gap"]:
    """Choose which node should run next."""

    if state["verdict"] == "ENOUGH":
        return "write_answer"

    return "report_gap"


# ---------------------------------------------------------------------------
# NODE 4A - WRITE ANSWER
# ---------------------------------------------------------------------------
def write_answer(state: DeskState) -> DeskState:
    """Answer only when the evidence is sufficient."""

    prompt = f"""
Answer the user's question using ONLY the evidence below.

QUESTION:
{state["question"]}

EVIDENCE:
{state["evidence"]}

Rules:
- Every factual claim must come from the evidence.
- Do not invent anything.
- Include at least one source URL from the evidence.
- If part of the question is not covered by the evidence, say so.
- Keep the answer under 180 words.
"""

    response = llm.invoke(prompt)

    state["output"] = response.content.strip()
    state["route_taken"] = "answered"

    return state


# ---------------------------------------------------------------------------
# NODE 4B - REPORT GAP
# ---------------------------------------------------------------------------
def report_gap(state: DeskState) -> DeskState:
    """Report missing evidence instead of answering the question."""

    prompt = f"""
The user's question could NOT be verified with the available evidence.

QUESTION:
{state["question"]}

SEARCH QUERY:
{state["query"]}

EVIDENCE:
{state["evidence"]}

ASSESSMENT:
{state["reasoning"]}

Do NOT answer the question.

Produce:
1. One sentence saying plainly that the claim or question could not be verified.
2. One or two short bullet points explaining what evidence is missing.
3. A final line in exactly this format:

NEXT SEARCH: <one useful search query to try next>

Do not invent facts.
"""

    response = llm.invoke(prompt)

    state["output"] = response.content.strip()
    state["route_taken"] = "gap reported"

    return state


# ---------------------------------------------------------------------------
# BUILD GRAPH
# ---------------------------------------------------------------------------
def build_graph():
    graph = StateGraph(DeskState)

    # Register all five nodes.
    graph.add_node("plan_query", plan_query)
    graph.add_node("run_search", run_search)
    graph.add_node("assess", assess)
    graph.add_node("write_answer", write_answer)
    graph.add_node("report_gap", report_gap)

    # Fixed part of the route.
    graph.set_entry_point("plan_query")

    graph.add_edge("plan_query", "run_search")
    graph.add_edge("run_search", "assess")

    # Conditional branch.
    graph.add_conditional_edges(
        "assess",
        choose_next,
        {
            "write_answer": "write_answer",
            "report_gap": "report_gap",
        },
    )

    # Both final routes go to END.
    graph.add_edge("write_answer", END)
    graph.add_edge("report_gap", END)

    return graph.compile()


# ---------------------------------------------------------------------------
# RUN GRAPH
# ---------------------------------------------------------------------------
def run(question: str) -> DeskState:
    return build_graph().invoke(
        {
            "question": question,
            "query": "",
            "evidence": "",
            "verdict": "",
            "reasoning": "",
            "output": "",
            "route_taken": "",
        }
    )


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main() -> int:
    question = (
        " ".join(sys.argv[1:]).strip()
        or "Anthropic was founded by former OpenAI employees"
    )

    result = run(question)

    print("=" * 70)
    print(f"QUESTION : {result['question']}")
    print("=" * 70)

    print(f"\n[1] SEARCH QUERY\n{result['query']}")

    print(f"\n[2] EVIDENCE ({len(result['evidence'])} chars)")
    print(result["evidence"][:700])

    print(f"\n[3] ASSESSMENT\n{result['reasoning']}")

    print("\n" + "=" * 70)
    print(f"VERDICT : {result['verdict']}")
    print(f"ROUTE   : {result['route_taken'].upper()}")
    print("=" * 70)

    print(result["output"])

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
