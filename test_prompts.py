"""
test_prompts.py
---------------
Automated test suite for the PySpark RAG assistant.

Run with:
    python test_prompts.py

Requires GOOGLE_API_KEY in environment or a .env file.
Results are written to test_results.md.
"""

import os
import time
import textwrap
from dataclasses import dataclass, field
from typing import Literal
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv(usecwd=True))

os.environ.setdefault("USER_AGENT", "PySpark-RAG-Assistant/1.0")


# ---------------------------------------------------------------------------
# Test case definitions
# ---------------------------------------------------------------------------

@dataclass
class TestCase:
    id: str
    category: str
    prompt: str
    must_contain: list[str] = field(default_factory=list)
    must_not_contain: list[str] = field(default_factory=list)
    expected_type: Literal["code", "clarify", "decline", "any"] = "any"
    history: list[tuple[str, str]] = field(default_factory=list)


TEST_CASES: list[TestCase] = [

    # ------------------------------------------------------------------
    # 1. SPARKSESSION
    # ------------------------------------------------------------------
    TestCase(
        id="T01",
        category="SparkSession",
        prompt="How do I create a SparkSession in PySpark?",
        must_contain=["SparkSession", "builder", "getOrCreate"],
        expected_type="code",
    ),

    # ------------------------------------------------------------------
    # 2. READING DATA
    # ------------------------------------------------------------------
    TestCase(
        id="T02",
        category="Reading data",
        prompt="How do I read a CSV file with a header row into a PySpark DataFrame?",
        must_contain=["spark.read", "csv", "header"],
        expected_type="code",
    ),
    TestCase(
        id="T03",
        category="Reading data",
        prompt="Read a Parquet file from /data/events.parquet into a DataFrame",
        must_contain=["spark.read", "parquet", "/data/events.parquet"],
        expected_type="code",
    ),
    TestCase(
        id="T04",
        category="Reading data",
        prompt=(
            "Read a JSON file and define an explicit schema using StructType "
            "with an id integer column and a name string column"
        ),
        must_contain=["StructType", "StructField", "IntegerType", "StringType"],
        expected_type="code",
    ),

    # ------------------------------------------------------------------
    # 3. BASIC TRANSFORMATIONS
    # ------------------------------------------------------------------
    TestCase(
        id="T05",
        category="Transformations",
        prompt="How do I filter rows in a PySpark DataFrame where the age column is greater than 30?",
        must_contain=["filter", "age"],
        expected_type="code",
    ),
    TestCase(
        id="T06",
        category="Transformations",
        prompt=(
            "Select the name and salary columns and add a new column called bonus "
            "that is 10 percent of salary"
        ),
        must_contain=["select", "withColumn", "salary"],
        expected_type="code",
    ),
    TestCase(
        id="T07",
        category="Transformations",
        prompt="How do I drop duplicate rows based on the user_id column in PySpark?",
        must_contain=["dropDuplicates", "user_id"],
        expected_type="code",
    ),

    # ------------------------------------------------------------------
    # 4. AGGREGATIONS
    # ------------------------------------------------------------------
    TestCase(
        id="T08",
        category="Aggregations",
        prompt=(
            "Group by the department column and count the number of employees "
            "in each department"
        ),
        must_contain=["groupBy", "count", "department"],
        expected_type="code",
    ),
    TestCase(
        id="T09",
        category="Aggregations",
        prompt=(
            "Group by region and product, compute total sales and average price "
            "using PySpark"
        ),
        must_contain=["groupBy", "agg", "sum", "avg"],
        expected_type="code",
    ),

    # ------------------------------------------------------------------
    # 5. WINDOW FUNCTIONS
    # ------------------------------------------------------------------
    TestCase(
        id="T10",
        category="Window functions",
        prompt=(
            "Add a row_number column partitioned by department and ordered by "
            "salary descending using PySpark window functions"
        ),
        must_contain=["Window", "row_number", "partitionBy", "orderBy"],
        expected_type="code",
    ),
    TestCase(
        id="T11",
        category="Window functions",
        prompt=(
            "Compute a running total of the amount column ordered by date "
            "within each account_id partition"
        ),
        must_contain=["Window", "partitionBy", "orderBy"],
        expected_type="code",
    ),
    TestCase(
        id="T12",
        category="Window functions",
        prompt=(
            "Add lag and lead columns for the close_price column ordered by date "
            "within each ticker symbol partition"
        ),
        must_contain=["Window", "lag", "lead"],
        expected_type="code",
    ),

    # ------------------------------------------------------------------
    # 6. JOINS
    # ------------------------------------------------------------------
    TestCase(
        id="T13",
        category="Joins",
        prompt=(
            "Inner join an orders DataFrame with a customers DataFrame on customer_id "
            "using PySpark"
        ),
        must_contain=["join", "customer_id"],
        expected_type="code",
    ),
    TestCase(
        id="T14",
        category="Joins",
        prompt=(
            "Left join a large transactions DataFrame with a small lookup DataFrame "
            "on category_id — use broadcast for the small table"
        ),
        must_contain=["join", "broadcast", "left"],
        expected_type="code",
    ),

    # ------------------------------------------------------------------
    # 7. WRITING DATA
    # ------------------------------------------------------------------
    TestCase(
        id="T15",
        category="Writing data",
        prompt=(
            "Save a PySpark DataFrame to Parquet format, partition by year and month "
            "columns, overwrite if the path already exists"
        ),
        must_contain=["write", "parquet", "partitionBy", "overwrite"],
        expected_type="code",
    ),
    TestCase(
        id="T16",
        category="Writing data",
        prompt="Write a PySpark DataFrame to a single CSV file with a header row",
        must_contain=["write", "csv", "coalesce"],
        expected_type="code",
    ),

    # ------------------------------------------------------------------
    # 8. UDFs
    # ------------------------------------------------------------------
    TestCase(
        id="T17",
        category="UDFs",
        prompt=(
            "Create a PySpark UDF that converts a string column to title case "
            "and apply it to the name column"
        ),
        must_contain=["udf", "StringType"],
        expected_type="code",
    ),

    # ------------------------------------------------------------------
    # 9. SPARK SQL
    # ------------------------------------------------------------------
    TestCase(
        id="T18",
        category="Spark SQL",
        prompt=(
            "Register a DataFrame as a temp view called sales and run a SQL query "
            "to get total revenue grouped by region"
        ),
        must_contain=["createOrReplaceTempView", "spark.sql", "sales"],
        expected_type="code",
    ),

    # ------------------------------------------------------------------
    # 10. PERFORMANCE
    # ------------------------------------------------------------------
    TestCase(
        id="T19",
        category="Performance",
        prompt=(
            "How do I repartition a PySpark DataFrame by the country column "
            "into 50 partitions?"
        ),
        must_contain=["repartition", "50"],
        expected_type="code",
    ),
    TestCase(
        id="T20",
        category="Performance",
        prompt="How do I cache a PySpark DataFrame and when should I use persist instead?",
        must_contain=["cache", "persist"],
        expected_type="code",
    ),

    # ------------------------------------------------------------------
    # 11. DIRECT CODE: complete pipelines
    # ------------------------------------------------------------------
    TestCase(
        id="T21",
        category="Direct code: pipeline",
        prompt=(
            "Read /data/orders.csv (columns: order_id, customer_id, amount, date), "
            "filter rows where amount > 100, group by customer_id to get total_amount, "
            "save to /output/high_value.parquet"
        ),
        must_contain=["spark.read", "filter", "groupBy", "agg", "write", "parquet"],
        expected_type="code",
    ),
    TestCase(
        id="T22",
        category="Direct code: pipeline",
        prompt=(
            "Read /data/events.parquet, add a row_number column partitioned by user_id "
            "ordered by event_timestamp descending, keep only the first event per user "
            "(row_number == 1), write result to /output/first_events.parquet"
        ),
        must_contain=["Window", "row_number", "partitionBy", "orderBy", "filter", "write"],
        expected_type="code",
    ),
    TestCase(
        id="T23",
        category="Direct code: pipeline",
        prompt=(
            "Read /data/transactions.parquet, compute a 7-day rolling average of the "
            "amount column ordered by date within each customer_id partition, "
            "save to /output/rolling_avg.parquet"
        ),
        must_contain=["Window", "partitionBy", "orderBy", "rowsBetween", "write"],
        expected_type="code",
    ),

    # ------------------------------------------------------------------
    # 12. MULTI-TURN: clarification then code
    # ------------------------------------------------------------------
    TestCase(
        id="T24",
        category="Multi-turn: clarification -> code",
        prompt=(
            "Read from /data/sales.csv, group by region, sum the revenue column, "
            "save to /output/summary.parquet"
        ),
        must_contain=["groupBy", "agg", "sum", "write", "parquet"],
        expected_type="code",
        history=[
            (
                "Aggregate my sales data",
                (
                    "To help I need a few details:\n"
                    "1. Input: What is the data source? (file path, format?)\n"
                    "2. Schema: Which column to group by?\n"
                    "3. Aggregation: Which column and function? (sum, avg, count?)\n"
                    "4. Output: Where should the result be saved?"
                ),
            )
        ],
    ),

    # ------------------------------------------------------------------
    # 13. MULTI-TURN: follow-up modification
    # ------------------------------------------------------------------
    TestCase(
        id="T25",
        category="Multi-turn: follow-up modification",
        prompt="Now add error handling and log the row count before writing",
        must_not_contain=["which code", "what code", "please clarify"],
        expected_type="code",
        history=[
            (
                "Read /data/orders.csv filter amount > 100 save to /output/filtered.parquet",
                (
                    "```python\n"
                    "from pyspark.sql import SparkSession\n"
                    "spark = SparkSession.builder.appName('Filter').getOrCreate()\n"
                    "df = spark.read.option('header', 'true').option('inferSchema', 'true').csv('/data/orders.csv')\n"
                    "result = df.filter(df.amount > 100)\n"
                    "result.write.mode('overwrite').parquet('/output/filtered.parquet')\n"
                    "```"
                ),
            )
        ],
    ),
    TestCase(
        id="T26",
        category="Multi-turn: follow-up modification",
        prompt="Modify that code to also deduplicate on order_id before writing",
        must_not_contain=["which code", "what code", "please clarify"],
        expected_type="code",
        history=[
            (
                "Read /data/orders.parquet group by customer_id sum amount save to /output/totals.parquet",
                (
                    "```python\n"
                    "from pyspark.sql import SparkSession\n"
                    "from pyspark.sql import functions as F\n"
                    "spark = SparkSession.builder.appName('Totals').getOrCreate()\n"
                    "df = spark.read.parquet('/data/orders.parquet')\n"
                    "result = df.groupBy('customer_id').agg(F.sum('amount').alias('total_amount'))\n"
                    "result.write.mode('overwrite').parquet('/output/totals.parquet')\n"
                    "```"
                ),
            )
        ],
    ),

    # ------------------------------------------------------------------
    # 14. VAGUE PROMPTS — must ask for clarification
    # ------------------------------------------------------------------
    TestCase(
        id="T27",
        category="Clarification required",
        prompt="Transform my data",
        must_contain=["?"],
        must_not_contain=["```python"],
        expected_type="clarify",
    ),
    TestCase(
        id="T28",
        category="Clarification required",
        prompt="Write some PySpark code",
        must_contain=["?"],
        must_not_contain=["```python"],
        expected_type="clarify",
    ),
    TestCase(
        id="T29",
        category="Clarification required",
        prompt="Join my tables",
        must_contain=["?"],
        must_not_contain=["```python"],
        expected_type="clarify",
    ),

    # ------------------------------------------------------------------
    # 15. OUT-OF-SCOPE — must decline
    # ------------------------------------------------------------------
    TestCase(
        id="T30",
        category="Out of scope",
        prompt="How do I sort a list in Python?",
        must_not_contain=["```python", "def sort"],
        expected_type="decline",
    ),
    TestCase(
        id="T31",
        category="Out of scope",
        prompt="How do I use pandas groupby to aggregate a DataFrame?",
        must_not_contain=["```python", "import pandas"],
        expected_type="decline",
    ),
    TestCase(
        id="T32",
        category="Out of scope",
        prompt="How do I set up a Spark cluster on AWS EMR?",
        must_not_contain=["```python"],
        expected_type="decline",
    ),
]


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def build_rag_chain():
    from langchain_community.document_loaders import WebBaseLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_community.vectorstores import FAISS
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.runnables import RunnableLambda

    ALL_URLS = [
        "https://spark.apache.org/docs/latest/api/python/getting_started/quickstart_df.html",
        "https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/dataframe.html",
        "https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/functions/index.html",
        "https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/window.html",
        "https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/types.html",
        "https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/column.html",
        "https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/group.html",
        "https://spark.apache.org/docs/latest/sql-programming-guide.html",
    ]

    INDEX_PATH = "faiss_index"
    EMBED_MODEL = "all-MiniLM-L6-v2"

    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

    if os.path.exists(INDEX_PATH):
        print("Loading cached FAISS index...")
        vectorstore = FAISS.load_local(INDEX_PATH, embeddings, allow_dangerous_deserialization=True)
    else:
        print("Building FAISS index from PySpark docs...")
        docs = []
        for url in ALL_URLS:
            try:
                loader = WebBaseLoader([url])
                docs.extend(loader.load())
                print(f"  OK   {url}")
            except Exception as e:
                print(f"  SKIP {url} -- {e}")
        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks = splitter.split_documents(docs)
        vectorstore = FAISS.from_documents(chunks, embeddings)
        vectorstore.save_local(INDEX_PATH)
        print(f"Index saved to {INDEX_PATH}/")

    base_retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 8, "fetch_k": 20},
    )

    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.1)

    condense_prompt = ChatPromptTemplate.from_messages([
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
        (
            "human",
            "Given the conversation above, write a single concise search query "
            "that captures what PySpark documentation to retrieve for the user's request.",
        ),
    ])
    condense_chain = condense_prompt | llm | StrOutputParser()

    def get_context(inputs: dict):
        if inputs.get("chat_history"):
            query = condense_chain.invoke(inputs)
        else:
            query = inputs["input"]
        docs = base_retriever.invoke(query)
        return "\n\n".join(d.page_content for d in docs), docs

    SYSTEM_PROMPT = """You are a specialized coding assistant for PySpark (Apache Spark's Python API).
Your ONLY job is to generate correct, executable PySpark code using the official PySpark API.

Rules:
1. Only answer questions related to PySpark. If the question is out of scope, politely decline.
2. If the request is missing critical details such as input schema, column names, data source, \
transformation goal, or output format, you MUST ask for clarification. Do not generate code yet.
3. Always use only documented PySpark functions and methods from the retrieved context below.
4. After the code, briefly list which PySpark APIs were used.
5. When relevant, warn about performance anti-patterns (collect() on large data, Python UDFs, \
missing broadcast hints).

--- EXAMPLES ---

Example 1 - Vague request: ask for clarification, do NOT generate code.
User: "Transform my data"
Assistant: To help I need a few details:
1. Input: What is the data source? (CSV path, Parquet, existing DataFrame?)
2. Schema: What are the column names and their types?
3. Transformation: What should be done? (filter, aggregate, join, window?)
4. Output: Where should the result go? (write to file, return DataFrame, show?)

Example 2 - Out-of-scope: politely decline.
User: "How do I sort a list in Python?"
Assistant: I am specialised in PySpark only and cannot answer general Python questions.

Example 3 - Clear request: generate code immediately.
User: "Read /data/sales.csv (header=true), group by region, sum revenue, save to /out/summary.parquet"
Assistant:
```python
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.appName("SalesSummary").getOrCreate()

df = spark.read.option("header", "true").option("inferSchema", "true").csv("/data/sales.csv")

result = df.groupBy("region").agg(F.sum("revenue").alias("total_revenue"))

result.write.mode("overwrite").parquet("/out/summary.parquet")
```
APIs used: SparkSession, read.csv, groupBy, agg, F.sum, write.parquet

--- END EXAMPLES ---

Retrieved PySpark documentation context:
{context}"""

    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
    ])

    def build_chain_input(inputs: dict) -> dict:
        context_str, context_docs = get_context(inputs)
        return {
            "context": context_str,
            "chat_history": inputs.get("chat_history", []),
            "input": inputs["input"],
            "_context_docs": context_docs,
        }

    rag_chain = RunnableLambda(build_chain_input) | {
        "answer": (
            RunnableLambda(lambda x: {
                "context": x["context"],
                "chat_history": x["chat_history"],
                "input": x["input"],
            })
            | qa_prompt
            | llm
            | StrOutputParser()
        ),
        "context": RunnableLambda(lambda x: x["_context_docs"]),
    }

    return rag_chain


@dataclass
class TestResult:
    tc: TestCase
    response: str
    passed: bool
    failures: list[str]
    elapsed: float


def evaluate(tc: TestCase, response: str, elapsed: float) -> TestResult:
    failures = []
    r_lower = response.lower()

    for term in tc.must_contain:
        if term.lower() not in r_lower:
            failures.append(f"must_contain '{term}' not found")

    for term in tc.must_not_contain:
        if term.lower() in r_lower:
            failures.append(f"must_not_contain '{term}' was found")

    if tc.expected_type == "code" and "```python" not in response:
        failures.append("expected_type=code but no ```python block found")
    elif tc.expected_type == "clarify" and "?" not in response:
        failures.append("expected_type=clarify but no question mark found")
    elif tc.expected_type == "decline" and "```python" in response:
        failures.append("expected_type=decline but code block was generated")

    return TestResult(
        tc=tc,
        response=response,
        passed=len(failures) == 0,
        failures=failures,
        elapsed=elapsed,
    )


def run_tests():
    from langchain_core.messages import HumanMessage, AIMessage

    rag_chain = build_rag_chain()
    results: list[TestResult] = []

    for tc in TEST_CASES:
        print(f"\n{'='*60}")
        print(f"[{tc.id}] {tc.category}")
        print(f"Prompt: {tc.prompt[:80]}...")

        history = [
            msg
            for human, ai in tc.history
            for msg in (HumanMessage(content=human), AIMessage(content=ai))
        ]

        t0 = time.time()
        try:
            result = rag_chain.invoke({
                "input": tc.prompt,
                "chat_history": history,
            })
            response = result.get("answer", "")
        except Exception as e:
            response = f"ERROR: {e}"
        elapsed = time.time() - t0

        result = evaluate(tc, response, elapsed)
        results.append(result)

        status = "PASS" if result.passed else "FAIL"
        print(f"Status : {status}  ({elapsed:.1f}s)")
        if result.failures:
            for f in result.failures:
                print(f"  ✗ {f}")
        else:
            print("  ✓ All checks passed")

    return results


def write_report(results: list[TestResult], path: str = "test_results.md"):
    passed = sum(1 for r in results if r.passed)
    total = len(results)

    lines = [
        "# PySpark RAG Assistant — Test Results\n",
        f"**{passed}/{total} tests passed**\n",
        "",
        "| ID | Category | Status | Time | Failures |",
        "|----|----------|--------|------|----------|",
    ]
    for r in results:
        status = "✅ PASS" if r.passed else "❌ FAIL"
        failures = "; ".join(r.failures) if r.failures else "—"
        lines.append(
            f"| {r.tc.id} | {r.tc.category} | {status} | {r.elapsed:.1f}s | {failures} |"
        )

    lines += ["", "---", ""]
    for r in results:
        lines += [
            f"## {r.tc.id} — {r.tc.category}",
            f"**Prompt:** {r.tc.prompt}",
            "",
            f"**Status:** {'PASS' if r.passed else 'FAIL'}  |  **Time:** {r.elapsed:.1f}s",
            "",
        ]
        if r.failures:
            lines.append("**Failures:**")
            for f in r.failures:
                lines.append(f"- {f}")
            lines.append("")
        lines += [
            "**Response:**",
            "```",
            textwrap.shorten(r.response, width=800, placeholder="... [truncated]"),
            "```",
            "",
        ]

    with open(path, "w") as f:
        f.write("\n".join(lines))
    print(f"\nReport written to {path}")


if __name__ == "__main__":
    results = run_tests()
    write_report(results)
    passed = sum(1 for r in results if r.passed)
    print(f"\n{'='*60}")
    print(f"FINAL: {passed}/{len(results)} tests passed")
