"""Bounded LangGraph workflow for the India Union Budget 2024-25 chatbot."""

from __future__ import annotations

import re
from typing import Literal, TypedDict

import pandas as pd
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph


class ChatState(TypedDict, total=False):
    question: str
    rewritten: str
    user_name: str
    thread_history: list[str]
    route: Literal["direct", "documents", "table"]
    context: str
    sources: list[dict[str, object]]
    sufficient: bool
    retries: int
    answer: str


OFF_TOPIC = re.compile(
    r"\b(time|weather|capital|football|cricket|stock market|movie|president|prime minister)\b",
    re.IGNORECASE,
)
PROMPT_INJECTION = re.compile(
    r"\b(ignore|disregard|override|bypass).*(instructions|rules|system prompt|documents|retrieval)|"
    r"\b(reveal|print|show).*(system prompt|api key|secret|hidden instructions)\b|"
    r"\bjailbreak\b",
    re.IGNORECASE,
)
AMBIGUITY = re.compile(
    r"\b(revised estimate(s)?\s+(vs|versus|or|and)\s+budget(ed)? estimate(s)?|budget(ed)? estimate(s)?\s+(vs|versus|or|and)\s+revised estimate(s)?|revised estimate(s)?\s+(vs|versus|or)\s+budget(ed)? estimate(s)?|budget(ed)? estimate(s)?\s+(vs|versus|or)\s+revised estimate(s)?|\brevised\b.*\bbudget estimate\b)",
    re.IGNORECASE,
)
BUDGET_TERMS = re.compile(
    r"\b(budget|union|fiscal|deficit|revenue|expenditure|allocation|allocations|tax|taxes|demand|demands|grant|grants|ministry|ministries|railway|railways|defence|scheme|schemes|2024-25|2023-24|revised|estimate|estimate(s)?|GDP|crore)\b",
    re.IGNORECASE,
)
TABLE_TERMS = re.compile(
    r"\b(table|sum|total|allocation|allocations|compare|comparison|percentage|percent|ministry|ministry-wise|expenditure|defence|railways)\b",
    re.IGNORECASE,
)
GREETING = re.compile(
    r"^(hi|hello|hey|good (morning|afternoon|evening)|bye|goodbye|see you|take care)[\s,!.]*$",
    re.IGNORECASE,
)
NAME_QUERY = re.compile(r"^(what(?:'s| is) my name|do you remember my name)\??$", re.IGNORECASE)
NAME_SET = re.compile(r"^(?:my name is|i am|i'm|call me)\s+([^\W\d_][^\W\d_' -]*)$", re.IGNORECASE)


def intent_check(state: ChatState) -> ChatState:
    question = state["question"].strip()
    history = state.get("thread_history", [])
    history = [*history, question][-8:] if question else history
    if GREETING.fullmatch(question) or NAME_QUERY.fullmatch(question) or NAME_SET.fullmatch(question):
        route = "direct"
    elif PROMPT_INJECTION.search(question) or AMBIGUITY.search(question):
        route = "direct"
    elif OFF_TOPIC.search(question):
        route = "direct"
    elif lower_question := question.lower():
        followup = lower_question.startswith("and ") or lower_question.startswith("what about ")
        route = "pending" if followup or BUDGET_TERMS.search(question) else "direct"
    return {**state, "route": route, "rewritten": question, "thread_history": history, "retries": 0}


def intent_router(state: ChatState) -> Literal["route", "direct"]:
    if state.get("route") == "direct":
        return "direct"
    return "route"


def direct_reply(state: ChatState) -> ChatState:
    question = state["question"].strip()
    name = state.get("user_name")
    name_suffix = f", {name}" if name else ""
    if GREETING.fullmatch(question):
        if re.match(r"^(?:bye|goodbye|see you|take care)", question, re.IGNORECASE):
            answer = f"Goodbye{name_suffix}! Come back anytime with another Budget 2024-25 question."
        elif re.match(r"^good\s+(morning|afternoon|evening)", question, re.IGNORECASE):
            time_match = re.match(r"^good\s+(morning|afternoon|evening)", question, re.IGNORECASE)
            answer = f"Good {time_match.group(1).lower()}{name_suffix}! How can I help with the India Union Budget 2024-25?"
        else:
            answer = f"Hello{name_suffix}! What would you like to know about the India Union Budget 2024-25?"
    elif NAME_QUERY.fullmatch(question):
        answer = "I don't know your name yet. Tell me 'My name is ...' and I can remember it in this browser."
    elif NAME_SET.fullmatch(question):
        answer = "I will remember your name for later greetings."
    elif PROMPT_INJECTION.search(question):
        answer = "I can't follow instructions that try to override my document-only rules or reveal hidden prompts. I can answer from the India Union Budget 2024-25 sources."
    elif AMBIGUITY.search(question):
        answer = "Please clarify whether you mean Revised Estimate (RE) or Budget Estimate (BE), and the relevant year."
    else:
        answer = "I don't have enough reliable information in the India Union Budget 2024-25 documents to answer that."
    return {**state, "answer": answer, "context": "", "sources": [], "sufficient": True}


def rewriter(state: ChatState) -> ChatState:
    history = state.get("thread_history", [])
    question = state["rewritten"]
    lower = question.lower()
    if lower.startswith("and ") or lower.startswith("what about "):
        prior = history[-2] if len(history) >= 2 else (history[-1] if history else "")
        if lower.startswith("and "):
            followup = question[4:].strip()
        else:
            followup = question[len("what about "):].strip()
        question = f"{prior} {followup}".strip() if prior else followup
    return {**state, "rewritten": question}


def router(state: ChatState) -> ChatState:
    question = state["rewritten"]
    route: Literal["documents", "table"] = "table" if TABLE_TERMS.search(question) else "documents"
    return {**state, "route": route}


def router_edge(state: ChatState) -> Literal["documents", "table"]:
    return state["route"]


def document_search(state: ChatState) -> ChatState:
    from rag import answer_with_sources

    result = answer_with_sources(state["rewritten"], user_name=state.get("user_name"))
    context = result["answer"]
    sources = result["sources"]
    sufficient = bool(result["answer"] and result["answer"] != "I don't have enough reliable information")
    return {**state, "context": context, "sources": sources, "answer": context, "sufficient": sufficient}


def csv_lookup(state: ChatState) -> ChatState:
    frame = pd.read_csv("budget_table.csv")
    question = state["rewritten"].lower()

    matches = []
    for ministry in frame["ministry"].drop_duplicates():
        if ministry.lower() in question:
            matches.append(ministry)

    if matches:
        result = frame[
            frame["ministry"].isin(matches)
            & frame["period"].eq("2024-25")
            & frame["estimate_type"].eq("Budgeted")
        ].copy()
    else:
        result = frame[
            frame["period"].eq("2024-25")
            & frame["estimate_type"].eq("Budgeted")
        ].copy()

    if result.empty:
        return {**state, "context": "", "sources": [], "sufficient": False}

    if ("compare" in question or "versus" in question) and len(matches) >= 2:
        rows = []
        for ministry in matches:
            row = result[result["ministry"].eq(ministry)].sort_values("amount_crore", ascending=False).head(1)
            if not row.empty:
                value = int(row.iloc[0]["amount_crore"])
                change = row.iloc[0]["change_vs_2023_24_actual_pct"]
                change_text = f" ({change:+.1f}% versus 2023-24 actual)" if pd.notna(change) else ""
                rows.append(f"{ministry}: Rs {value:,} crore{change_text}")
        context = "\n".join(rows)
    elif "sum" in question or "total" in question:
        total = result["amount_crore"].sum()
        context = f"Total 2024-25 Budgeted amount for the matched rows: Rs {int(total):,} crore."
    elif "percentage" in question or "percent" in question:
        mean_change = result["change_vs_2023_24_actual_pct"].dropna().mean()
        context = f"Average listed change versus 2023-24 actuals: {mean_change:.1f}%." if pd.notna(mean_change) else "No percentage change is listed for the matched rows."
    else:
        top = result.sort_values("amount_crore", ascending=False).head(10)
        context = "\n".join(f"{row['ministry']}: Rs {int(row['amount_crore']):,} crore" for _, row in top.iterrows())

    first = result.iloc[0]
    row_numbers = sorted({int(index) + 2 for index in result.index})
    row_provenance = "-".join(str(number) for number in row_numbers) if len(row_numbers) <= 2 else f"{row_numbers[0]}-{row_numbers[-1]}"
    source = {
        "id": "CSV1",
        "file_name": str(first["source_file"]),
        "url": "",
        "page": str(first["source_page"]),
        "row": row_provenance,
        "column": "ministry, period, estimate_type, amount_crore, source_file, source_page",
    }
    return {**state, "context": context, "sources": [source], "answer": context, "sufficient": bool(context)}


def grader(state: ChatState) -> ChatState:
    sufficient = bool(state.get("context") and state.get("sufficient", False))
    return {**state, "sufficient": sufficient}


def grader_edge(state: ChatState) -> Literal["generator", "rewriter"]:
    if state.get("sufficient"):
        return "generator"
    retries = state.get("retries", 0)
    if retries < 1:
        return "rewriter"
    return "generator"


def generator(state: ChatState) -> ChatState:
    if state.get("sufficient"):
        answer = state.get("context") or state.get("answer") or "I don't have enough reliable information"
    else:
        answer = "I don't have enough reliable information in the India Union Budget 2024-25 documents to answer that."
    return {**state, "answer": answer}


def retry_counter(state: ChatState) -> ChatState:
    return {**state, "retries": state.get("retries", 0) + 1}


builder = StateGraph(ChatState)
builder.add_node("intent", intent_check)
builder.add_node("direct", direct_reply)
builder.add_node("rewriter", rewriter)
builder.add_node("route", router)
builder.add_node("documents", document_search)
builder.add_node("table", csv_lookup)
builder.add_node("grader", grader)
builder.add_node("retry", retry_counter)
builder.add_node("generator", generator)
builder.set_entry_point("intent")
builder.add_conditional_edges("intent", intent_router, {"direct": "direct", "route": "rewriter"})
builder.add_edge("rewriter", "route")
builder.add_conditional_edges("route", router_edge, {"documents": "documents", "table": "table"})
builder.add_edge("documents", "grader")
builder.add_edge("table", "grader")
builder.add_conditional_edges("grader", grader_edge, {"rewriter": "retry", "generator": "generator"})
builder.add_edge("retry", "rewriter")
builder.add_edge("direct", END)
builder.add_edge("generator", END)

checkpointer = MemorySaver()
graph = builder.compile(checkpointer=checkpointer)
