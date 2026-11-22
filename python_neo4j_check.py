
"""
Neo4j AuraDB connectivity check.

Run from the folder containing your .env file:

    python python_neo4j_check.py

Tests:
    0. Python and packages
    1. Environment settings
    2. Internet, DNS and database port
    3. Neo4j driver login
    4. Database and version
    5. Read and write
    6. RAG application features

Temporary test nodes and indexes are removed after testing.
"""

import os
import re
import socket
import sys
import time
import uuid
from urllib.parse import urlparse

RESULTS = []


# ---------------------------------------------------------
# Helper functions
# ---------------------------------------------------------

def show(step, status, message, fix=""):
    RESULTS.append((step, status))
    print(f"[{status}] {step}: {message}")

    if fix:
        for line in fix.strip().splitlines():
            print(f"         -> {line.strip()}")


def header(text):
    print(f"\n=== {text} " + "=" * max(3, 60 - len(text)))


def tcp(host, port, seconds=8):
    try:
        with socket.create_connection((host, port), timeout=seconds):
            return True, ""
    except OSError as e:
        return False, str(e)


# ---------------------------------------------------------
# STEP 0: Python and packages
# ---------------------------------------------------------

header("STEP 0: Python and packages")

print(f"Python {sys.version.split()[0]} | running from: {os.getcwd()}")

try:
    import neo4j
    from neo4j import GraphDatabase

    from neo4j.exceptions import (
        AuthError,
        ClientError,
        ConfigurationError,
        Neo4jError,
        ServiceUnavailable
    )

    show(
        "neo4j package",
        "PASS",
        f"version {getattr(neo4j, '__version__', 'unknown')}"
    )

except ImportError:
    show(
        "neo4j package",
        "FAIL",
        "The neo4j package is not installed.",
        "Run: python -m pip install neo4j python-dotenv"
    )
    sys.exit(1)


try:
    from dotenv import find_dotenv, load_dotenv

    env_file = find_dotenv(usecwd=True)

    if env_file:
        load_dotenv(env_file)
        show(".env file", "PASS", f"Found at {env_file}")
    else:
        show(
            ".env file",
            "WARN",
            "No .env file found. Using system environment variables.",
            "Run this script from the folder containing your .env file."
        )

except ImportError:
    show(
        "python-dotenv",
        "WARN",
        "Not installed. The .env file will not be loaded.",
        "Run: python -m pip install python-dotenv"
    )


# ---------------------------------------------------------
# STEP 1: Settings
# ---------------------------------------------------------

header("STEP 1: Settings in .env")

URI = os.getenv("NEO4J_URI", "")
USER = os.getenv("NEO4J_USERNAME", "neo4j")
PASSWORD = os.getenv("NEO4J_PASSWORD", "")
DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")

if URI != URI.strip() or URI.strip().startswith(("'", '"')):
    show(
        "NEO4J_URI whitespace/quotes",
        "WARN",
        "URI contains whitespace or quotation marks.",
        "Remove surrounding spaces and quotes in .env."
    )

URI, USER, PASSWORD, DATABASE = (
    v.strip().strip("'\"")
    for v in (URI, USER, PASSWORD, DATABASE)
)

if not URI:
    show(
        "NEO4J_URI",
        "FAIL",
        "URI is missing or empty.",
        "Add NEO4J_URI=neo4j+s://<id>.databases.neo4j.io to .env"
    )
    sys.exit(1)

parsed = urlparse(URI)

SCHEMES = {
    "neo4j",
    "neo4j+s",
    "neo4j+ssc",
    "bolt",
    "bolt+s",
    "bolt+ssc"
}

if parsed.scheme in ("http", "https"):
    show(
        "NEO4J_URI scheme",
        "FAIL",
        "A web URL was provided instead of a database URI.",
        "Use the Connection URI from your AuraDB console."
    )
    sys.exit(1)

if parsed.scheme not in SCHEMES or not parsed.hostname:
    show(
        "NEO4J_URI",
        "FAIL",
        f"Invalid Neo4j URI: {URI}",
        "Use a URI such as neo4j+s://xxxx.databases.neo4j.io"
    )
    sys.exit(1)

HOST = parsed.hostname
PORT = parsed.port or 7687

IS_AURA = HOST.endswith(".databases.neo4j.io")

show(
    "NEO4J_URI",
    "PASS",
    f"scheme={parsed.scheme}, host={HOST}, port={PORT}, "
    f"{'AuraDB' if IS_AURA else 'Self-hosted'}"
)

if IS_AURA and parsed.scheme in ("neo4j", "bolt"):
    show(
        "URI encryption",
        "WARN",
        "AuraDB requires encrypted connections.",
        "Use neo4j+s:// or the recommended encrypted URI."
    )

show("NEO4J_USERNAME", "PASS", USER)

show(
    "NEO4J_PASSWORD",
    "PASS" if PASSWORD else "FAIL",
    f"{len(PASSWORD)} characters" if PASSWORD else "Password is empty."
)

show("NEO4J_DATABASE", "PASS", DATABASE)

if not PASSWORD:
    sys.exit(1)


# ---------------------------------------------------------
# STEP 2: Internet and port connectivity
# ---------------------------------------------------------

header("STEP 2: Internet and database connectivity")

try:
    ip = socket.getaddrinfo(HOST, PORT)[0][4][0]

    show(
        "DNS lookup",
        "PASS",
        f"{HOST} -> {ip}"
    )

    dns_ok = True

except OSError as e:

    dns_ok = False

    show(
        "DNS lookup",
        "FAIL",
        f"Cannot find database host: {e}",
        "Check your AuraDB URI, DNS, VPN and internet connection."
    )


web_ok, _ = tcp("console.neo4j.io", 443)

show(
    "Internet HTTPS 443",
    "PASS" if web_ok else "WARN",
    "Reachable" if web_ok else "Neo4j console is not reachable."
)

port_ok = False

if dns_ok:

    port_ok, err = tcp(HOST, PORT)

    if port_ok:
        show(
            f"Database port {PORT}",
            "PASS",
            "Connection opens."
        )

    else:
        show(
            f"Database port {PORT}",
            "FAIL",
            f"Cannot connect: {err}",
            "Check whether AuraDB is paused or whether your firewall/VPN blocks TCP 7687."
        )

else:
    show(
        f"Database port {PORT}",
        "FAIL",
        "Skipped because DNS lookup failed."
    )


if not dns_ok or not port_ok:

    print("\nStopping: Fix the connectivity problem before continuing.")
    sys.exit(1)


# ---------------------------------------------------------
# STEP 3: Driver login
# ---------------------------------------------------------

header("STEP 3: Neo4j driver login")

candidates = [URI]

if IS_AURA:

    alternatives = [
        f"neo4j+ssc://{HOST}",
        f"bolt+s://{HOST}:{PORT}",
        f"bolt+ssc://{HOST}:{PORT}"
    ]

    for alt in alternatives:

        if alt not in candidates:
            candidates.append(alt)


WORKING = None
driver = None

for uri in candidates:

    started = time.time()
    d = None

    try:

        d = GraphDatabase.driver(
            uri,
            auth=(USER, PASSWORD),
            connection_timeout=8,
            connection_acquisition_timeout=15,
            max_connection_lifetime=200
        )

        d.verify_connectivity()

        with d.session(database=DATABASE) as s:
            s.run("RETURN 1").consume()

        show(
            f"Login via {uri.split('://')[0]}",
            "PASS",
            f"Connected in {time.time() - started:.1f}s"
        )

        WORKING = uri
        driver = d
        break

    except AuthError:

        if d:
            d.close()

        show(
            "Driver authentication",
            "FAIL",
            "Username or password is incorrect.",
            "Check NEO4J_USERNAME and NEO4J_PASSWORD in .env."
        )

        sys.exit(1)

    except ServiceUnavailable as e:

        if d:
            d.close()

        show(
            f"Login via {uri.split('://')[0]}",
            "FAIL",
            f"Connection unavailable: {str(e)[:200]}"
        )

    except (
        ConfigurationError,
        ClientError,
        Neo4jError,
        OSError
    ) as e:

        if d:
            d.close()

        show(
            f"Login via {uri.split('://')[0]}",
            "FAIL",
            f"{type(e).__name__}: {str(e)[:200]}"
        )

    except Exception as e:

        if d:
            d.close()

        show(
            f"Login via {uri.split('://')[0]}",
            "FAIL",
            f"{type(e).__name__}: {str(e)[:200]}"
        )


if WORKING is None:

    print("\nNo connection method worked.")

    print("Check:")
    print("1. AuraDB instance status.")
    print("2. Database URI.")
    print("3. Username and password.")
    print("4. Firewall and VPN.")

    sys.exit(1)


if WORKING != URI:

    show(
        "Recommended .env change",
        "WARN",
        f"Working URI: {WORKING}",
        f"Set NEO4J_URI={WORKING} in your .env file."
    )


# ---------------------------------------------------------
# STEP 4: Database and version
# ---------------------------------------------------------

header("STEP 4: Database and version")

try:

    with driver.session(database=DATABASE) as s:

        # Select only Neo4j Kernel to avoid multiple records.
        row = s.run("""
            CALL dbms.components()
            YIELD name, versions, edition
            WHERE name = 'Neo4j Kernel'
            RETURN name, versions[0] AS v, edition
        """).single(strict=True)

        VERSION = row["v"]

        show(
            "Server",
            "PASS",
            f"{row['name']} {VERSION} ({row['edition']})"
        )

        # FIX: Handle versions such as 5.27-aura correctly.
        version_match = re.match(
            r"^(\d+)\.(\d+)",
            VERSION
        )

        if version_match:

            major_minor = tuple(
                int(x) for x in version_match.groups()
            )

            supported = major_minor >= (5, 11)

            show(
                "Vector index support",
                "PASS" if supported else "FAIL",
                (
                    f"Version {VERSION} is new enough (5.11+)"
                    if supported
                    else f"Version {VERSION} is too old for vector indexes"
                ),
                "" if supported else "Create a newer AuraDB instance."
            )

        else:

            show(
                "Vector index support",
                "WARN",
                f"Could not parse version: {VERSION}"
            )

except (ClientError, Neo4jError, ValueError) as e:

    show(
        "Database/version",
        "FAIL",
        f"{type(e).__name__}: {str(e)[:200]}"
    )

    driver.close()
    sys.exit(1)


# ---------------------------------------------------------
# STEP 5: Read and write test
# ---------------------------------------------------------

header("STEP 5: Read and write test")

TAG = uuid.uuid4().hex[:8]

try:

    with driver.session(database=DATABASE) as s:

        s.run(
            """
            CREATE (:__ConnTest {
                tag: $t,
                name: 'hello graph'
            })
            """,
            t=TAG
        ).consume()

        found = s.run(
            """
            MATCH (n:__ConnTest {tag: $t})
            RETURN n.name AS name
            """,
            t=TAG
        ).single()

        show(
            "Write + read",
            "PASS" if found and found["name"] == "hello graph" else "FAIL",
            "Created a node and read it back."
            if found and found["name"] == "hello graph"
            else "Node was not found after writing."
        )

except Neo4jError as e:

    show(
        "Write + read",
        "FAIL",
        f"{type(e).__name__}: {str(e)[:200]}",
        "Check database write permissions."
    )

finally:

    try:

        with driver.session(database=DATABASE) as s:

            s.run(
                """
                MATCH (n:__ConnTest {tag: $t})
                DELETE n
                """,
                t=TAG
            ).consume()

            left = s.run(
                """
                MATCH (n:__ConnTest {tag: $t})
                RETURN count(n) AS c
                """,
                t=TAG
            ).single()["c"]

            show(
                "Cleanup",
                "PASS" if left == 0 else "WARN",
                "Test node removed."
                if left == 0
                else "Test node still exists."
            )

    except Neo4jError as e:

        show(
            "Cleanup",
            "WARN",
            f"Could not verify cleanup: {str(e)[:150]}"
        )


# ---------------------------------------------------------
# STEP 6: RAG application features
# ---------------------------------------------------------

header("STEP 6: Features required by the RAG application")

tests = [

    (
        "Unique constraint",
        """
        CREATE CONSTRAINT conn_test_c IF NOT EXISTS
        FOR (n:__ConnTest)
        REQUIRE n.tag IS UNIQUE
        """,
        "DROP CONSTRAINT conn_test_c IF EXISTS"
    ),

    (
        "Full-text index",
        """
        CREATE FULLTEXT INDEX conn_test_ft IF NOT EXISTS
        FOR (n:__ConnTest)
        ON EACH [n.name]
        """,
        "DROP INDEX conn_test_ft IF EXISTS"
    ),

    (
        "Vector index",
        """
        CREATE VECTOR INDEX conn_test_vec IF NOT EXISTS
        FOR (n:__ConnTest)
        ON (n.embedding)
        OPTIONS {
            indexConfig: {
                `vector.dimensions`: 3,
                `vector.similarity_function`: 'cosine'
            }
        }
        """,
        "DROP INDEX conn_test_vec IF EXISTS"
    )

]


with driver.session(database=DATABASE) as s:

    for name, create, drop in tests:

        try:

            s.run(create).consume()

            show(
                name,
                "PASS",
                "Can be created."
            )

        except Neo4jError as e:

            show(
                name,
                "FAIL",
                f"{type(e).__name__}: {str(e)[:160]}"
            )

        finally:

            try:
                s.run(drop).consume()

            except Neo4jError:
                pass


    # Check required procedures
    try:

        names = {
            r["name"]
            for r in s.run("""
                SHOW PROCEDURES
                YIELD name
                WHERE name IN [
                    'db.index.fulltext.queryNodes',
                    'db.index.vector.queryNodes',
                    'db.awaitIndexes'
                ]
                RETURN name
            """)
        }

        for proc in (
            "db.index.fulltext.queryNodes",
            "db.index.vector.queryNodes",
            "db.awaitIndexes"
        ):

            show(
                f"Procedure {proc}",
                "PASS" if proc in names else "FAIL",
                "Available" if proc in names else "Missing"
            )

    except Neo4jError as e:

        show(
            "Procedure list",
            "WARN",
            f"Could not list procedures: {str(e)[:120]}"
        )


# ---------------------------------------------------------
# STEP 7: Close connection
# ---------------------------------------------------------

driver.close()


# ---------------------------------------------------------
# FINAL SUMMARY
# ---------------------------------------------------------

header("FINAL SUMMARY")

for step, status in RESULTS:
    print(f"  [{status}] {step}")


fails = [
    step
    for step, status in RESULTS
    if status == "FAIL"
    and not (step.startswith("Login via") and WORKING)
]

if fails:

    print(f"\n{len(fails)} problem(s) found.")

    print("Fix the failed checks above and run again.")

elif WORKING != URI:

    print("\nNeo4j connection works using an alternative URI.")

    print("Update your .env file:")

    print(f"NEO4J_URI={WORKING}")

else:

    print("\nAll good!")

    print("Your Neo4j AuraDB connection is ready.")

sys.exit(1 if fails else 0)
