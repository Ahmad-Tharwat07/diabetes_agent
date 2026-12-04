"""
The three Phase-1 functions wrapped as LangGraph/LangChain tools.

Each tool:
  - has a docstring -> this is the description the LLM reads to decide when to use it
  - returns a JSON string -> a clear, structured result the LLM can read
  - never raises: errors are returned as {"status": "error", "message": ...}
"""
import json
import sys
from pathlib import Path

from langchain_core.tools import tool

# Let Python find the ml/, vector_db/ and graph_db/ folders (they are one level up)
sys.path.insert(0, str(Path(__file__).parent.parent))

from ml.ml_tool import predict_diabetes_risk as _predict
from vector_db.vector_tool import retrieve_passages as _retrieve
from graph_db.graph_tool import query_knowledge_graph as _query_kg


@tool
def predict_diabetes_risk(age: float, bmi: float, glucose_level: float,
                          physical_activity_level: str, family_history: int, smoker: int) -> str:
    """Predict whether a person is at risk of diabetes using a trained ML classification model.
    Use it only when the user gives ALL six values; if any are missing, ask the user for them first.

    Args:
        age: age in years
        bmi: body mass index (kg/m^2)
        glucose_level: blood glucose level in mg/dL
        physical_activity_level: exactly one of "low", "moderate", "high"
        family_history: 1 if a parent/brother/sister has diabetes, otherwise 0
        smoker: 1 if the person smokes, otherwise 0
    """
    try:
        result = _predict(age=age, bmi=bmi, glucose_level=glucose_level,
                          physical_activity_level=physical_activity_level,
                          family_history=family_history, smoker=smoker)
        return json.dumps({"status": "ok", **result})
    except Exception as e:
        return json.dumps({"status": "error", "message": str(e)})


@tool
def search_diabetes_documents(query: str) -> str:
    """Search health-education documents about diabetes (what it is, types, symptoms,
    risk factors, screening tests, prevention, prediabetes, complications).
    Returns the 3 most relevant passages with their source file.
    Use it for explanations, advice and "what/why/how" questions.

    Args:
        query: the question or topic to search for, e.g. "how to prevent type 2 diabetes"
    """
    try:
        passages = _retrieve(query, k=3)
        return json.dumps({"status": "ok", "passages": passages})
    except Exception as e:
        return json.dumps({"status": "error", "message": str(e)})


@tool
def query_knowledge_graph(entity: str, relationship: str = "ANY") -> str:
    """Look up an entity in the diabetes knowledge graph (Neo4j) and return its relationships as facts.
    Entity types: Condition, Symptom, RiskFactor, ScreeningTest, Prevention.
    Use it for short factual links, e.g. symptoms of a condition, its risk factors,
    which tests screen for it (with the result ranges), or what prevents it.

    Args:
        entity: entity name or part of it, e.g. "Prediabetes", "Type 2 Diabetes", "Obesity", "A1C"
        relationship: "ANY" (default) or one of: HAS_SYMPTOM, INCREASES_RISK_OF,
                      SCREENS_FOR, PREVENTS, LEADS_TO
    """
    try:
        return json.dumps(_query_kg(entity, relationship))
    except Exception as e:
        return json.dumps({"status": "error", "message": str(e)})


TOOLS = [predict_diabetes_risk, search_diabetes_documents, query_knowledge_graph]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}
