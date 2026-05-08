"""
app.py — PySpark RAG Coding Assistant (Streamlit UI)

Run with:
    streamlit run app.py

Requires GOOGLE_API_KEY in environment or a .env file.
"""

import os
import time
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="PySpark Assistant",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# API key guard
# ---------------------------------------------------------------------------
def _ensure_api_key() -> bool:
    if os.environ.get("GOOGLE_API_KEY"):
        return True
    if "api_key_entered" in st.session_state and st.session_state.api_key_entered:
        return True

    st.title("⚡ PySpark Coding Assistant")
    st.warning(
        "No `GOOGLE_API_KEY` found. Enter it below, or add it to a `.env` file "
        "in the same directory and restart the app."
    )
    with st.form("api_key_form"):
        key = st.text_input("Google API Key", type="password")
        submitted = st.form_submit_button("Continue")
        if submitted and key:
            os.environ["GOOGLE_API_KEY"] = key
            st.session_state.api_key_entered = True
            st.rerun()
    return False


# ---------------------------------------------------------------------------
# RAG chain — cached so it only builds once per session
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def build_rag_chain():
    from langchain_community.document_loaders import WebBaseLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_community.vectorstores import FAISS
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.runnables import RunnableLambda

    os.environ.setdefault("USER_AGENT", "PySpark-RAG-Assistant/1.0")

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
        vectorstore = FAISS.load_local(
            INDEX_PATH, embeddings, allow_dangerous_deserialization=True
        )
    else:
        docs = []
        failed = []
        for url in ALL_URLS:
            try:
                loader = WebBaseLoader([url])
                docs.extend(loader.load())
            except Exception as e:
                failed.append(f"{url}: {e}")

        if not docs:
            raise RuntimeError(
                "Failed to load any documentation pages.\n" + "\n".join(failed)
            )

        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks = splitter.split_documents(docs)
        vectorstore = FAISS.from_documents(chunks, embeddings)
        vectorstore.save_local(INDEX_PATH)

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
1. Only answer questions related to PySpark. If the question is out of scope (general Python, \
pandas, infrastructure/cluster setup, other frameworks), politely decline.
2. If the request is missing critical details — input schema, column names, data source path, \
transformation goal, output format, join keys, or aggregation columns — you MUST ask for \
clarification. Do NOT generate code yet.
3. Always use only documented PySpark functions and methods from the retrieved context below.
4. After the code, briefly list which PySpark APIs were used.
5. When relevant, warn about performance anti-patterns (e.g., collect() on large DataFrames, \
Python UDFs vs built-in functions, missing broadcast hints for small tables).

--- EXAMPLES ---

Example 1 — Vague request: ask for clarification, do NOT generate code.
User: "Transform my data"
Assistant: To help I need a few details:
1. **Input**: What is the data source? (CSV path, Parquet, existing DataFrame name?)
2. **Schema**: What are the column names and their types?
3. **Transformation**: What should be done? (filter, aggregate, join, window function?)
4. **Output**: Where should the result go? (write to Parquet/CSV, return DataFrame, show?)

Example 2 — Out-of-scope: politely decline.
User: "How do I sort a list in Python?"
Assistant: I'm specialised in PySpark and can't help with general Python questions. \
If you have a PySpark question, I'm happy to help!

Example 3 — Clear request: generate code immediately.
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


# ---------------------------------------------------------------------------
# Session state helpers
# ---------------------------------------------------------------------------
def _init_session():
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "lc_history" not in st.session_state:
        st.session_state.lc_history = []
    if "sources" not in st.session_state:
        st.session_state.sources = {}


def _reset_conversation():
    st.session_state.messages = []
    st.session_state.lc_history = []
    st.session_state.sources = {}


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def render_sidebar():
    with st.sidebar:
        st.title("⚡ PySpark Assistant")
        st.caption("Powered by LangChain · FAISS · Gemini")
        st.divider()

        st.subheader("Controls")
        if st.button("🗑️ Clear conversation", use_container_width=True):
            _reset_conversation()
            st.rerun()

        st.divider()
        st.subheader("Example prompts")
        examples = [
            "Read /data/orders.csv, filter amount > 100, save to /out/filtered.parquet",
            "Group by department and compute avg salary and max bonus",
            "Add a row_number column partitioned by user_id ordered by timestamp desc",
            "Left join transactions with a small lookup table — use broadcast",
            "Create a UDF that masks the last 4 digits of a credit card number",
            "Register a DataFrame as a temp view and query it with spark.sql()",
        ]
        for i, ex in enumerate(examples):
            if st.button(ex, use_container_width=True, key=f"ex_{i}"):
                st.session_state.pending_prompt = ex
                st.rerun()

        st.divider()
        st.subheader("Index status")
        index_exists = os.path.exists("faiss_index")
        if index_exists:
            st.success("✅ FAISS index cached on disk")
            if st.button("🔄 Rebuild index", use_container_width=True):
                import shutil
                shutil.rmtree("faiss_index", ignore_errors=True)
                st.cache_resource.clear()
                st.rerun()
        else:
            st.info("⏳ Index will be built on first load (~60s)")

        st.divider()
        st.subheader("Anti-pattern watch")
        st.markdown(
            "The assistant will flag these when relevant:\n"
            "- `collect()` on large DataFrames\n"
            "- Python UDFs (use built-in `F.*` instead)\n"
            "- Missing `broadcast()` on small join tables\n"
            "- `repartition()` when `coalesce()` suffices\n"
            "- `count()` inside loops"
        )


# ---------------------------------------------------------------------------
# Main chat UI
# ---------------------------------------------------------------------------
def render_chat(rag_chain):
    from langchain_core.messages import HumanMessage, AIMessage

    st.title("⚡ PySpark Coding Assistant")
    st.caption(
        "Ask me anything about PySpark. I'll generate executable code using the official API "
        "and flag performance anti-patterns when relevant."
    )

    for i, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and i in st.session_state.sources:
                srcs = st.session_state.sources[i]
                if srcs:
                    with st.expander("📚 Sources", expanded=False):
                        for src in srcs:
                            st.markdown(f"- {src}")

    prompt = st.session_state.pop("pending_prompt", None)

    if user_input := (st.chat_input("Ask about PySpark...") or prompt):
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            placeholder = st.empty()
            full_response = ""
            sources = []
            t0 = time.time()

            try:
                chain_input = {
                    "input": user_input,
                    "chat_history": st.session_state.lc_history,
                }

                with st.spinner("Retrieving docs..."):
                    result = rag_chain.invoke(chain_input)

                full_response = result.get("answer", "")
                context_docs = result.get("context", [])

                seen: set[str] = set()
                for doc in context_docs:
                    src = doc.metadata.get("source", "")
                    if src and src not in seen:
                        sources.append(src)
                        seen.add(src)

                words = full_response.split(" ")
                streamed = ""
                for word in words:
                    streamed += word + " "
                    placeholder.markdown(streamed + "▌")

            except Exception as e:
                full_response = f"⚠️ Error: {e}"
                placeholder.markdown(full_response)

            elapsed = time.time() - t0
            placeholder.markdown(full_response)

            if sources:
                with st.expander("📚 Sources", expanded=False):
                    for src in sources:
                        st.markdown(f"- [{src}]({src})")

            st.caption(f"⏱ {elapsed:.1f}s")

        st.session_state.messages.append({"role": "assistant", "content": full_response})
        turn_index = len(st.session_state.messages) - 1
        if sources:
            st.session_state.sources[turn_index] = sources

        st.session_state.lc_history.append(HumanMessage(content=user_input))
        st.session_state.lc_history.append(AIMessage(content=full_response))

        if len(st.session_state.lc_history) > 20:
            st.session_state.lc_history = st.session_state.lc_history[-20:]


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main():
    if not _ensure_api_key():
        return

    _init_session()
    render_sidebar()

    with st.spinner("⚙️ Loading RAG chain (first run builds the index ~60s)..."):
        try:
            rag_chain = build_rag_chain()
        except Exception as e:
            st.error(f"Failed to build RAG chain: {e}")
            st.stop()

    render_chat(rag_chain)


if __name__ == "__main__":
    main()
