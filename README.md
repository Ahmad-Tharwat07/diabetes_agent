# Diabetes Risk Assessment Assistant

An agentic AI assistant (Project 1) built with **LangGraph**. A local LLM reads the user's
question, picks one of three tools, reads the tool's JSON result, and decides what to do next:
call another tool, ask the user for missing information, or give the final answer. It runs at
most **5 iterations**.

> **Educational use only.** This is not a medical diagnosis or treatment tool.

## The three tools

| Tool | Type | What it does | Files |
|---|---|---|---|
| `predict_diabetes_risk` | ML classification | Logistic Regression on 6 features (age, BMI, glucose, activity level, family history, smoker) returns *At risk / Not at risk* plus a probability | `ml/train_model.py`, `ml/ml_tool.py`, `ml/diabetes_model.joblib` |
| `search_diabetes_documents` | Vector DB (ChromaDB) | Semantic search over 8 health-education documents (43 chunks, `nomic-embed-text` embeddings), returns the top 3 passages with their source file | `vector_db/build_vector_db.py`, `vector_db/vector_tool.py`, `vector_db/chroma_store/` |
| `query_knowledge_graph` | Graph DB (Neo4j) | Looks up conditions, symptoms, risk factors, screening tests and prevention steps and their relationships | `graph_db/setup.cypher`, `graph_db/build_graph_db.py`, `graph_db/graph_tool.py` |

Each tool works on its own (run its file directly for a demo), and `agent/tools.py` wraps all
three as LangChain/LangGraph tools.

## Architecture

![LangGraph workflow](docs/architecture.svg)

```mermaid
flowchart TD
    U[User question] --> L[llm node<br/>decide next action as JSON]
    L -->|tool selected| T[tools node<br/>run tool, return JSON]
    L -->|ask_user / final_answer| E([END])
    L -->|invalid reply, iterations left| L
    L -->|invalid reply, 5 used| F
    T --> C{iteration < 5?}
    C -->|yes| L
    C -->|no| F[final node<br/>found + unresolved]
    F --> E
    T -.-> V[(ChromaDB)]
    T -.-> G[(Neo4j)]
    T -.-> M[ML model]
```

* **State** (`AgentState`): `messages`, `decision`, `tool_results`, `iteration`.
* **LLM node**: increments the iteration and asks `gemma3:4b` (Ollama, JSON mode) for one decision
  `{reasoning, action, args, answer}`. The tool descriptions in the system prompt come from the
  tools' docstrings.
* **Tool node**: runs the selected tool. The result goes back to the LLM as
  `TOOL RESULT (<tool>): {json}`.
* **Conditional edges**: `after_llm` routes to a tool, to END, or retries after an invalid reply.
  `after_tools` loops back to the LLM, or goes to the final node when all 5 iterations are used.
* **Final node**: when iterations run out, writes an answer with what was found and what is
  still unresolved.
* **Why JSON decisions instead of `bind_tools`**: `gemma3:4b` does not support Ollama's native
  tool calling. The LLM therefore returns its decision as JSON, and our own tool node runs the tool.
* **Error handling**: tools never raise. They return `{"status": "error", ...}`, and the ML
  tool rejects unrealistic values. Bad LLM output is reported back to the LLM and retried. The
  CLI catches any remaining error, so it never crashes.
* **Logging**: every iteration's number, reasoning, action, tool input and tool output goes to
  `agent/logs/agent_log.txt`.

## Project layout

```
diabetes_agent/
├── agent/            agent_graph.py (LangGraph), tools.py, main.py (CLI), run_tests.py, logs/
├── data/             diabetes_risk_dataset.csv, docs/docs/*.txt (8 documents)
├── ml/               train_model.py, ml_tool.py, diabetes_model.joblib
├── vector_db/        build_vector_db.py, vector_tool.py, chroma_store/ (saved Chroma DB)
├── graph_db/         setup.cypher, build_graph_db.py, graph_tool.py
├── docs/             architecture.svg
├── docker-compose.yml
└── requirements.txt
```

## Installation

Requirements: Python 3.11+, Docker, and [Ollama](https://ollama.com).

```powershell
pip install -r requirements.txt
ollama pull gemma3:4b
ollama pull nomic-embed-text
docker compose up -d          # Chroma on :8000 (uses vector_db/chroma_store), Neo4j on :7474/:7687
```

## Building the artifacts

The trained model (`ml/diabetes_model.joblib`) and the vector database (`vector_db/chroma_store/`)
are already included. Run these steps to rebuild them, and to build the Neo4j graph:

```powershell
python ml/train_model.py              # 1. preprocess the data, train, evaluate, save the model
python vector_db/build_vector_db.py   # 2. chunk the documents, embed them, store them in Chroma
python graph_db/build_graph_db.py     # 3. create the nodes and relationships in Neo4j (required once)
```

Test each tool on its own:

```powershell
python ml/ml_tool.py
python vector_db/vector_tool.py
python graph_db/graph_tool.py
```

## Running the agent

```powershell
python agent/main.py        # interactive chat; type "exit" to quit
python agent/run_tests.py   # runs the test questions and writes agent/logs/agent_log.txt
```

## Test logs

`agent/logs/agent_log.txt` holds the output of `run_tests.py`. It covers a full prediction, a
question with missing values (the agent asks the user), a document search, a graph query, a
question that needs several tools, and invalid input (handled without crashing).
