"""
Run a few example questions through the agent and save everything to logs/agent_log.txt
(the "Test Logs" deliverable).

Run:  python agent/run_tests.py
"""
from langchain_core.messages import HumanMessage

from agent_graph import LOG_FILE, run_agent

TEST_QUESTIONS = [
    # ML tool (all six values given)
    "I am 55 years old, BMI 31, glucose 140, low physical activity, my father has diabetes, I don't smoke. Am I at risk?",
    # Missing information -> the agent should ask instead of guessing
    "Can you predict my diabetes risk? I'm 40 and my BMI is 27.",
    # Vector database
    "How can I prevent type 2 diabetes?",
    # Graph database
    "What are the condition and risk factors of type 2?",
    # Several tools
    "What are the risk factors for type 2 diabetes, and how can I reduce them?",
    "I am 50, BMI 33, glucose 130, low activity, my mother has diabetes, I smoke. "
    "What is my risk, and which screening tests can check for type 2 diabetes?",
    # Invalid input -> tool error handled without crashing
    "Predict my risk: age 45, BMI 29, glucose 110, activity extreme, no family history, smoker.",
]
LOG_FILE.unlink(missing_ok=True)  # start a fresh log
for question in TEST_QUESTIONS:
    answer, _ = run_agent([HumanMessage(question)])
    print("=" * 80)

print(f"\nAll test logs saved to {LOG_FILE}")
