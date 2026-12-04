from neo4j import GraphDatabase

NEO4J_URI = "bolt://localhost:7687"
NEO4J_AUTH = None

# Relationship types that exist in the graph (see setup.cypher)
RELATIONSHIP_TYPES = ["PREVENTS", "LEADS_TO", "HAS_SYMPTOM", "INCREASES_RISK_OF", "SCREENS_FOR"]

# Step 2: the query is written once; $entity and $relationship are filled in safely at run time
FIND_RELATIONS = """
MATCH (n)
WHERE toLower(n.name) CONTAINS toLower($entity)
MATCH (n)-[r]-(m)
WHERE $relationship = 'ANY' OR type(r) = $relationship
RETURN DISTINCT startNode(r).name AS from_name, labels(startNode(r))[0] AS from_type,
       type(r) AS relationship, properties(r) AS details,
       endNode(r).name AS to_name, labels(endNode(r))[0] AS to_type
LIMIT 60
"""

LIST_ENTITIES = "MATCH (n) RETURN labels(n)[0] AS type, n.name AS name ORDER BY type, name"


# Step 1: connect (create the driver once and reuse it)
_driver = None


def get_driver():
    global _driver
    if _driver is None:
        _driver = GraphDatabase.driver(NEO4J_URI, auth=NEO4J_AUTH)
    return _driver


def query_knowledge_graph(entity: str, relationship: str = "ANY") -> dict:
    """
    Find an entity by (partial) name and return all its relationships.

    Args:
        entity: name or part of a name, e.g. "Prediabetes", "type 2", "smok"
        relationship: "ANY" (default) or one of RELATIONSHIP_TYPES, e.g. "PREVENTS"

    Returns one of:
        {"status": "ok", "entity": ..., "relationship": ..., "facts": [str, ...]}
        {"status": "not_found", "message": ..., "known_entities": [str, ...]}
        {"status": "error", "message": ...}
    """
    # Step 3a: validate the input
    if not isinstance(entity, str) or not entity.strip():
        return {"status": "error", "message": "entity must be a non-empty name"}
    relationship = (relationship or "ANY").strip().upper()
    if relationship != "ANY" and relationship not in RELATIONSHIP_TYPES:
        return {"status": "error",
                "message": f"Unknown relationship '{relationship}'. Use 'ANY' or one of {RELATIONSHIP_TYPES}"}

    # Step 3b: run the query (errors are returned, never raised)
    try:
        with get_driver().session() as session:
            rows = session.run(FIND_RELATIONS, entity=entity.strip(), relationship=relationship).data()
            if not rows:
                known = session.run(LIST_ENTITIES).data()
                return {"status": "not_found",
                        "message": f"No '{relationship}' relationships found for '{entity}'. "
                                   "Try again with one of the known entity names.",
                        "known_entities": [f"{k['name']} ({k['type']})" for k in known]}
    except Exception as e:
        return {"status": "error", "message": f"Could not query Neo4j: {e}"}

    # Step 4: format each row as one readable fact
    facts = []
    for r in rows:
        fact = f"{r['from_name']} ({r['from_type']}) -[{r['relationship']}]-> {r['to_name']} ({r['to_type']})"
        if r["details"]:
            fact += f" {r['details']}"
        facts.append(fact)
    return {"status": "ok", "entity": entity, "relationship": relationship, "facts": facts}


if __name__ == "__main__":
    # Quick standalone demo: normal queries, a partial name, a not-found case and an error case
    examples = [
        ("Type 2 Diabetes", "PREVENTS"),
        ("Prediabetes", "ANY"),
        ("smok", "ANY"),            # partial name -> finds "Stop Smoking"
        ("cancer", "ANY"),          # not found -> returns the known entity names
        ("Prediabetes", "CURES"),   # invalid relationship -> error
    ]
    for entity, rel in examples:
        result = query_knowledge_graph(entity, rel)
        print(f"\nquery_knowledge_graph({entity!r}, {rel!r}) -> {result['status']}")
        if result["status"] == "ok":
            for fact in result["facts"][:6]:
                print("  ", fact)
        elif result["status"] == "not_found":
            print("  ", result["message"])
            print("   known:", result["known_entities"])
        else:
            print("  ", result["message"])
