"""Block until the Neo4j service next to the dev container accepts Bolt connections (max ~2 min)."""

import os
import sys
import time

from neo4j import GraphDatabase

uri = os.environ.get("GKG_TEST_NEO4J_URI", "bolt://localhost:7687")
auth = (os.environ.get("GKG_TEST_NEO4J_USER", "neo4j"), os.environ.get("GKG_TEST_NEO4J_PASSWORD", ""))
for attempt in range(60):
    try:
        with GraphDatabase.driver(uri, auth=auth) as driver:
            driver.verify_connectivity()
        print(f"Neo4j ready after {attempt * 2}s")
        sys.exit(0)
    except Exception:  # noqa: BLE001 - any failure means "not ready yet"
        time.sleep(2)
print("Neo4j did not become ready", file=sys.stderr)
sys.exit(1)
