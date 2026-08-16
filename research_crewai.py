"""
Module 2 Bridge Project - CrewAI

Same Evidence Desk job as the LangGraph version.

In LangGraph:
    YOU explicitly control the branch in code.

In CrewAI:
    a manager LLM decides which agent works and how the task proceeds.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Prevent CrewAI from pausing and asking about tracing.
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")

from crewai import Agent, Crew, LLM, Process, Task  # noqa: E402
from crewai.tools import tool  # noqa: E402
from dotenv import find_dotenv, load_dotenv  # noqa: E402

try:
    from crewai.events.listeners.tracing.utils import mark_first_execution_done

    mark_first_execution_done()
except Exception:
    pass


# ---------------------------------------------------------------------------
# IMPORT SEARCH TOOL
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from search_tools import web_search  # noqa: E402


# ---------------------------------------------------------------------------
# LOAD ENVIRONMENT
# ---------------------------------------------------------------------------
load_dotenv()
load_dotenv(find_dotenv(usecwd=True))

api_key = os.environ.get("OPENROUTER_API_KEY")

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
llm = LLM(
    model="openrouter/openai/gpt-4o-mini",
    temperature=0,
    api_key=api_key,
)


# ---------------------------------------------------------------------------
# TODO 2 - WEB SEARCH TOOL
# ---------------------------------------------------------------------------
@tool("Web Search")
def search_web(query: str) -> str:
    """
    Search the web for evidence about a question, claim, company, person,
    product, organization, or topic.

    The tool returns plain-text findings with source URLs.

    It may also return exactly:

    NO_RESULTS
    when the search worked but found nothing useful.

    SEARCH_UNAVAILABLE
    when the search service could not be reached.

    Always report the tool's actual result and never replace missing evidence
    with your own memory or assumptions.
    """

    return web_search(query)


# ---------------------------------------------------------------------------
# BUILD CREW
# ---------------------------------------------------------------------------
def build_crew() -> Crew:

    # -----------------------------------------------------------------------
    # TODO 3 - RESEARCHER
    # -----------------------------------------------------------------------
    researcher = Agent(
        role="Evidence Researcher",

        goal=(
            "Find reliable evidence for the user's question using the Web "
            "Search tool and preserve the source URLs."
        ),

        backstory=(
            "You are a careful evidence researcher. You use the Web Search "
            "tool to investigate claims and questions. You report exactly "
            "what the search returned and preserve all useful source URLs. "
            "If the tool returns NO_RESULTS, you explicitly report that no "
            "useful results were found. If it returns SEARCH_UNAVAILABLE, "
            "you explicitly report that the search could not run. "
            "You never substitute your own memory or general knowledge when "
            "search evidence is missing."
        ),

        tools=[search_web],
        llm=llm,
        verbose=True,
        max_iter=4,
    )


    # -----------------------------------------------------------------------
    # TODO 4 - WRITER
    # -----------------------------------------------------------------------
    writer = Agent(
        role="Evidence Writer",

        goal=(
            "Produce a short evidence-based answer when verification is "
            "possible, or clearly refuse when the evidence is insufficient."
        ),

        backstory=(
            "You are a cautious writer who values correctness over sounding "
            "confident. You only use the evidence provided by the research. "
            "If the evidence is insufficient, missing, NO_RESULTS, or "
            "SEARCH_UNAVAILABLE, you would rather say that the claim could "
            "not be verified than produce a plausible but unsupported answer."
        ),

        llm=llm,
        verbose=True,
        max_iter=4,
    )


    # -----------------------------------------------------------------------
    # TODO 5 - RESEARCH TASK
    # -----------------------------------------------------------------------
    research_task = Task(
    description="""
Investigate the following question or claim:

{question}

Use the Web Search tool.

Your job is to:
- create ONE short search query
- prefer the main named entity when possible
- for claims about a company, person, product, or organization,
  avoid copying the whole claim into the search query
- actually call the Web Search tool
- report exactly what the tool returns
- preserve all useful source URLs
- do not replace missing search evidence with your own knowledge

If the tool returns exactly NO_RESULTS, clearly say that the search worked
but found no useful evidence.

If the tool returns exactly SEARCH_UNAVAILABLE, clearly say that the search
could not be performed.

Do not invent evidence.
""",

    expected_output=(
        "A factual research report containing the search evidence and "
        "source URLs, or a clear statement that the result was "
        "NO_RESULTS or SEARCH_UNAVAILABLE."
    ),
)


    # -----------------------------------------------------------------------
    # TODO 6 - WRITING TASK
    # -----------------------------------------------------------------------
    write_task = Task(
        description="""
Produce the final Evidence Desk result for:

{question}

Use ONLY the research evidence produced during this crew execution.

There are TWO possible outcomes.

OUTCOME 1 - EVIDENCE IS ENOUGH

If the evidence clearly supports an answer:

- Begin with exactly:
  VERDICT: ANSWERED

- Answer the question using only the evidence.
- Keep the answer under 180 words.
- Include at least one real source URL from the research.
- Do not invent any facts.

OUTCOME 2 - EVIDENCE IS NOT ENOUGH

If the evidence does not support an answer, or the search returned
NO_RESULTS or SEARCH_UNAVAILABLE:

- Begin with exactly:
  VERDICT: COULD NOT VERIFY

- Do NOT answer the original question.
- Write one sentence saying the claim or question could not be verified.
- Explain briefly what evidence is missing.
- End with exactly this format:

NEXT SEARCH: <one useful search query to try next>

Never guess or fill missing information from memory.
""",

        expected_output=(
            "Either an evidence-based answer beginning with "
            "'VERDICT: ANSWERED' and containing a source URL, or a refusal "
            "beginning with 'VERDICT: COULD NOT VERIFY' and ending with "
            "'NEXT SEARCH: <query>'."
        ),
    )


    # -----------------------------------------------------------------------
    # TODO 7 - HIERARCHICAL CREW
    # -----------------------------------------------------------------------
    return Crew(
        agents=[researcher, writer],
        tasks=[research_task, write_task],

        process=Process.hierarchical,

        manager_llm=llm,

        verbose=True,
        tracing=False,
    )


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main() -> int:

    question = (
        " ".join(sys.argv[1:]).strip()
        or "Anthropic was founded by former OpenAI employees"
    )

    result = str(
        build_crew().kickoff(
            inputs={
                "question": question
            }
        )
    )

    print("\n" + "=" * 70)
    print(f"QUESTION : {question}")
    print("=" * 70)

    print(result)


    # -----------------------------------------------------------------------
    # TODO 8 - GUESS WHICH ROUTE THE CREW TOOK
    # -----------------------------------------------------------------------
    result_upper = result.upper()

    if "VERDICT: COULD NOT VERIFY" in result_upper:
        route = "GAP REPORTED"

    elif "VERDICT: ANSWERED" in result_upper:
        route = "ANSWERED"

    else:
        route = "UNKNOWN"


    print("\n" + "=" * 70)
    print(f"ROUTE : {route}")
    print("=" * 70)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
