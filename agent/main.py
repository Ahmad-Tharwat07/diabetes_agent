"""
Ollama (gemma3:4b + nomic-embed-text), Chroma, Neo4j 
"""
from langchain_core.messages import HumanMessage

from agent_graph import run_agent

print("Diabetes Risk Assessment Assistant")
print("Type 'exit' to quit.\n")

history = []
while True:
    question = input("--------- You ---------\n-> ").strip()
    if not question:
        continue
    if question.lower() in ("exit", "quit"):
        break

    history.append(HumanMessage(question))
    answer, history = run_agent(history)
    
    print(f"\n========= Agent =========\n{answer}\n")
