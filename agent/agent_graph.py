import json
import operator
from datetime import datetime
from pathlib import Path
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from tools import TOOLS, TOOLS_BY_NAME

MODEL_NAME = "gemma3:4b"
MAX_ITERATIONS = 5
LOG_FILE = Path(__file__).parent / "logs" / "agent_log.txt"

# The tool descriptions come straight from the tools' docstrings
TOOL_DESCRIPTIONS = "\n\n".join(f"### {t.name}\n{t.description}" for t in TOOLS)

SYSTEM_PROMPT = f"""You are a Diabetes Risk Assessment Assistant for EDUCATION only (not medical diagnosis).

You can use these tools:

{TOOL_DESCRIPTIONS}

Every reply must be ONE JSON object with these keys:
  "reasoning": one short sentence about what you will do and why
  "action":    "predict_diabetes_risk", "search_diabetes_documents", "query_knowledge_graph",
               "ask_user" or "final_answer"
  "args":      the tool arguments as an object (use {{}} for ask_user / final_answer)
  "answer":    your message to the user (only for ask_user / final_answer, otherwise "")

Examples:
{{"reasoning": "User asks about prevention, search the documents.", "action": "search_diabetes_documents", "args": {{"query": "prevent type 2 diabetes"}}, "answer": ""}}
{{"reasoning": "Age and BMI are given but glucose, activity, family history and smoking are missing.", "action": "ask_user", "args": {{}}, "answer": "To predict your risk I also need: your glucose level, activity level (low/moderate/high), whether a parent or sibling has diabetes, and whether you smoke."}}
{{"reasoning": "The tool results answer the question.", "action": "final_answer", "args": {{}}, "answer": "..."}}

Rules:
- Choose tools based on the question. Use only the tools you need; you may answer after one tool call.
- For a risk prediction you need ALL six values. If any are missing, use "ask_user". Never guess values.
- Copy the user's values into the tool arguments EXACTLY as the user wrote them. Never change or "correct"
  a value yourself; if the tool says a value is invalid, use "ask_user" to ask for a valid one.
- If a tool returns "error" or "not_found", fix the input and try again, or explain the problem.
- Do not call the same tool with the same arguments twice.
- Base your final answer ONLY on the TOOL RESULT messages. Never invent numbers, facts or sources.
  Mention the source documents you used. Keep it short and remind the user to see a health professional."""

FINAL_PROMPT = """You have used all {n} iterations. Do not call any more tools and do not reply in JSON.
Using ONLY the tool results above, write the final answer in plain text with two parts:
1. What you found.
2. What is still unresolved."""


# ---------- State: what the graph remembers while it runs ----------
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    decision: dict
    tool_results: Annotated[list, operator.add]
    iteration: int


llm_json = ChatOllama(model=MODEL_NAME, temperature=0, format="json", num_ctx=8192)  # decisions
llm_text = ChatOllama(model=MODEL_NAME, temperature=0, num_ctx=8192)                 # final summary


def log(text: str) -> None:
    """Print a line and also save it to the log file (used for the test logs)."""
    # print(text)
    LOG_FILE.parent.mkdir(exist_ok=True)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(text + "\n")


# ---------- Node 1: LLM decides the next action ----------
def llm_node(state: AgentState) -> dict:
    iteration = state["iteration"] + 1
    log(f"\n--- Iteration {iteration} ---")

    # Pass the system prompt and whole convo till now; the LLM replies with one JSON decision, e.g.
    # {'reasoning': '...', 'action': 'search_diabetes_documents', 'args': {'query': '...'}, 'answer': ''}
    try:
        raw = llm_json.invoke([SystemMessage(SYSTEM_PROMPT)] + state["messages"]).content
        decision = json.loads(raw)
        if not isinstance(decision, dict):
            raise ValueError("the reply is not a JSON object")
        action = decision.get("action", "final_answer")
        if action not in TOOLS_BY_NAME and action not in ("ask_user", "final_answer"):
            raise ValueError(f"unknown action '{action}'")
    except Exception as e:
        # Bad JSON, unknown action or the LLM is unreachable: do not crash.
        # Tell the LLM what went wrong; the loop retries while iterations are left.
        log(f"Action: invalid LLM output -> {e}")
        note = HumanMessage(f"SYSTEM NOTE: your last reply was invalid ({e}). "
                            "Reply with ONE JSON object exactly as described in the instructions.")
        return {"messages": [note], "decision": {"action": "invalid"}, "iteration": iteration}

    raw = json.dumps(decision)
    log(f"Reasoning: {decision.get('reasoning', '')}")
    log(f"Action: {action}")

    if action in TOOLS_BY_NAME:
        log(f"Tool input: {json.dumps(decision.get('args', {}))}")
        message = AIMessage(raw)  # keep the decision in the history so the LLM sees what it did
    else:
        # ask_user / final_answer: the answer is shown to the user
        message = AIMessage(decision.get("answer") or "Sorry, I could not produce an answer.")

    return {"messages": [message], "decision": decision, "iteration": iteration}


# ---------- Node 2: run the selected tool ----------
def tool_node(state: AgentState) -> dict:
    name = state["decision"]["action"]
    args = state["decision"].get("args") or {}

    try:
        output = TOOLS_BY_NAME[name].invoke(args)
    except Exception as e:  # e.g. missing or wrongly typed arguments
        output = json.dumps({"status": "error", "message": f"Invalid tool input: {e}"})

    log(f"Tool output: {output}")
    # The result goes back to the LLM as a clearly labelled JSON message
    message = HumanMessage(f"TOOL RESULT ({name}): {output}")
    return {"messages": [message], "tool_results": [{"tool": name, "input": args, "output": output}]}


# ---------- Node 3: forced final answer when iterations run out ----------
def final_node(state: AgentState) -> dict:
    log(f"\n--- Max iterations ({MAX_ITERATIONS}) reached: writing final answer ---")
    prompt = [SystemMessage(SYSTEM_PROMPT)] + state["messages"] + \
             [HumanMessage(FINAL_PROMPT.format(n=MAX_ITERATIONS))]
    try:
        answer = llm_text.invoke(prompt).content
    except Exception as e:
        answer = f"Sorry, the language model failed: {e}"
    return {"messages": [AIMessage(answer)]}


# ---------- Conditional edges ----------
def after_llm(state: AgentState) -> str:
    """Tool chosen -> run it. Invalid reply -> try again (or forced final answer if no
    iterations are left). ask_user / final_answer -> finish."""
    action = state["decision"].get("action")
    if action in TOOLS_BY_NAME:
        return "tools"
    if action == "invalid":
        return "llm" if state["iteration"] < MAX_ITERATIONS else "final"
    return END


def after_tools(state: AgentState) -> str:
    """Iterations left? -> back to the LLM. Otherwise -> forced final answer."""
    return "llm" if state["iteration"] < MAX_ITERATIONS else "final"


# ---------- Build the graph ----------
builder = StateGraph(AgentState)
builder.add_node("llm", llm_node)
builder.add_node("tools", tool_node)
builder.add_node("final", final_node)

builder.add_edge(START, "llm")
builder.add_conditional_edges("llm", after_llm, ["tools", "llm", "final", END])
builder.add_conditional_edges("tools", after_tools, ["llm", "final"])
builder.add_edge("final", END)

agent = builder.compile()


def run_agent(history: list) -> tuple[str, list]:
    """Run the agent on the conversation so far. Returns (answer, updated history)."""
    log(f"\n===== User: {history[-1].content} =====")
    try:
        result = agent.invoke({"messages": history, "decision": {}, "tool_results": [], "iteration": 0})
    except Exception as e:  # last safety net: the chat must never crash
        answer = f"Sorry, something went wrong: {e}"
        log(f"\nAgent error: {e}")
        return answer, history + [AIMessage(answer)]

    answer = result["messages"][-1].content
    log(f"\nFinal answer: {answer}\n(iterations used: {result['iteration']}, "
        f"tool calls: {len(result['tool_results'])})")
    return answer, result["messages"]
