"""
Build the diabetes knowledge graph in Neo4j.

  1. Delete the old graph (so re-running doesn't create duplicates)
  2. Run setup.cypher, which creates all the nodes and relationships

Run:  python graph_db/build_graph_db.py
"""
from pathlib import Path

from graph_tool import get_driver

SETUP_FILE = Path(__file__).parent / "setup.cypher"

with get_driver().session() as session:
    session.run("MATCH (n) DETACH DELETE n")            # 1. empty the database
    session.run(SETUP_FILE.read_text(encoding="utf-8"))  # 2. create the graph

    nodes = session.run("MATCH (n) RETURN count(n) AS c").single()["c"]
    rels = session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]

print(f"Graph built: {nodes} nodes, {rels} relationships.")
print("See it at http://localhost:7474  ->  MATCH (n) RETURN n")
