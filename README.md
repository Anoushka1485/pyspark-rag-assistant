# PySpark RAG Coding Assistant

A retrieval-augmented coding assistant for [PySpark](https://spark.apache.org/docs/latest/api/python/) (Apache Spark's Python API).

## Files

| File | Purpose |
|------|---------|
| `app.py` | Streamlit web UI — the main way to use the assistant |
| `test_prompts.py` | Automated test suite (32 cases across 15 categories) |
| `requirements.txt` | Python dependencies |

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set your API key

Create a `.env` file in this directory:

```
GOOGLE_API_KEY=your_key_here
```

Get a key at [aistudio.google.com](https://aistudio.google.com).

```bash
echo ".env" >> .gitignore
```

### 3. Run

**Streamlit UI:**
```bash
streamlit run app.py
```

**Automated tests:**
```bash
python test_prompts.py
```
Results are written to `test_results.md`.

## First run note

On first run the assistant fetches 8 PySpark documentation pages and builds
a FAISS vector index (~60 seconds). The index is saved to `faiss_index/` and
loaded instantly on all subsequent runs.

To force a rebuild:
```bash
rm -rf faiss_index/
```
Or use the **Rebuild index** button in the Streamlit sidebar.

## Architecture

```
User question
     ↓
History-aware retriever
  (condenses history + question → search query)
     ↓
FAISS MMR search (k=8, fetch_k=20)
  over PySpark docs chunks (500 char / 50 overlap)
     ↓
Gemini 2.5 Flash (temp=0.1)
  (system prompt + chat history + retrieved context)
     ↓
Answer + source URLs
```

## What it handles

| Prompt type | Behaviour |
|-------------|-----------|
| Clear PySpark request (source, schema, transformation, output given) | Generates executable PySpark code immediately |
| Vague request (missing schema, columns, output format) | Asks clarifying questions |
| Out-of-scope (general Python, pandas, cluster setup) | Politely declines |
| Follow-up ("add error handling to that code") | Uses conversation history to understand the reference |

## Performance anti-patterns flagged

The assistant warns about these when relevant:

- `collect()` on large DataFrames — brings all data to the driver
- Python UDFs — much slower than built-in `pyspark.sql.functions`
- Missing `broadcast()` hint on small join tables
- `repartition()` when `coalesce()` would suffice (reducing partitions)
- `count()` called inside loops

## Test categories

| Range | Category |
|-------|----------|
| T01 | SparkSession creation |
| T02–T04 | Reading data (CSV, Parquet, JSON with schema) |
| T05–T07 | Basic transformations (filter, withColumn, dropDuplicates) |
| T08–T09 | Aggregations (groupBy + count, multi-column agg) |
| T10–T12 | Window functions (row_number, running total, lag/lead) |
| T13–T14 | Joins (inner, broadcast left join) |
| T15–T16 | Writing data (Parquet with partitioning, single CSV) |
| T17 | UDFs |
| T18 | Spark SQL (createOrReplaceTempView + spark.sql) |
| T19–T20 | Performance (repartition, cache vs persist) |
| T21–T23 | Direct code: complete pipelines |
| T24 | Multi-turn: clarification then code |
| T25–T26 | Multi-turn: follow-up modification |
| T27–T29 | Vague prompts — clarification required |
| T30–T32 | Out-of-scope — must decline |
