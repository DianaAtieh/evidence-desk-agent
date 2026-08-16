# Module 2 Bridge Project — Evidence Desk

This project implements the Evidence Desk using **LangGraph** and **CrewAI**.  
The agent searches for evidence and either answers with a source or refuses when the evidence is insufficient.

## Test Results

### 1. LangGraph — Real Claim

**Input:**
```text
Microsoft is a technology company
```

**Result:**
```text
Search Query: Microsoft
VERDICT: ENOUGH
ROUTE: ANSWERED
```

The agent found evidence confirming the claim and included this source:

```text
https://en.wikipedia.org/wiki/Microsoft
```

### 2. LangGraph — Nonsense Claim

**Input:**
```text
the flurbotron 9000 was released in 2019
```

**Result:**
```text
VERDICT: NOT_ENOUGH
ROUTE: GAP REPORTED

The claim could not be verified.

NEXT SEARCH: flurbotron 9000 product release date
```

### 3. CrewAI — Real Claim

**Input:**
```text
Microsoft is a technology company
```

The Researcher searched for:

```text
Microsoft technology company
```

The search returned `NO_RESULTS`.

**Result:**
```text
VERDICT: COULD NOT VERIFY
ROUTE: GAP REPORTED
```

CrewAI safely refused instead of answering without evidence.

### 4. CrewAI — Nonsense Claim

**Input:**
```text
the flurbotron 9000 was released in 2019
```

**Result:**
```text
VERDICT: COULD NOT VERIFY
ROUTE: GAP REPORTED

NEXT SEARCH: "flurbotron 9000 release date."
```

CrewAI did not invent a release date.

---

## Reflection

### 1. Which framework would you ship for a production evidence desk, and why?

I would ship **LangGraph** because the decision path is explicit and easier to control and debug. In this experiment, LangGraph also successfully verified the real claim, while CrewAI's researcher chose a search query that returned no results.

### 2. Did each framework refuse the nonsense query?

Yes. Both LangGraph and CrewAI refused to answer the Flurbotron claim because there was not enough evidence. Neither framework invented a release date.

### 3. Where does the decision live in each framework? Which one can you prove is safer?

In **LangGraph**, the decision lives explicitly in the graph:

```text
ENOUGH → write_answer
NOT_ENOUGH → report_gap
```

In **CrewAI**, the decision is delegated to the manager LLM and agents through their instructions.

LangGraph is easier to prove safe because I can inspect the graph and see exactly which path is taken when evidence is insufficient.

### 4. Why can `report_gap` suggest a `NEXT SEARCH` but not actually perform it?

Because `report_gap` currently goes directly to `END`.

```text
report_gap → END
```

There is no loop connecting it back to the search node. To actually perform another search, the graph would need another edge that sends the workflow back to search.
