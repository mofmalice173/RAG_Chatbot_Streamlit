import base64
import os
import re
import tempfile
import uuid
import streamlit as st  # type: ignore[import-not-found]
from langchain_classic.retrievers import (
    EnsembleRetriever,
    MultiVectorRetriever,
    ParentDocumentRetriever,
)
from langchain_classic.storage import InMemoryByteStore, InMemoryStore
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import Chroma, FAISS
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import (
    CharacterTextSplitter,
    Language,
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
    TokenTextSplitter,
)

# --- Page Config ---
st.set_page_config(page_title="PDF RAG Chatbot", page_icon="📄", layout="wide")

# --- Session State Initialization ---
if "page" not in st.session_state:
    st.session_state.page = "setup"
if "rag_config" not in st.session_state:
    st.session_state.rag_config = {}
if "messages" not in st.session_state:
    st.session_state.messages = []


# --- Helper Functions for Ingestion & Chunking ---
def load_documents(tmp_path, ingestion_mode, clean_whitespace):
    """Extracts Document objects based on the selected ingestion mode."""
    if ingestion_mode in [
        "Page-by-Page (Default)",
        "Single Merged Document",
        "Merged with Inline Page Markers",
    ]:
        loader = PyPDFLoader(tmp_path)
        docs = loader.load()

        if clean_whitespace:
            for doc in docs:
                doc.page_content = " ".join(doc.page_content.split())

        if ingestion_mode == "Single Merged Document" and docs:
            merged_text = "\n\n".join(doc.page_content for doc in docs)
            return [Document(page_content=merged_text, metadata=docs[0].metadata)]

        if ingestion_mode == "Merged with Inline Page Markers" and docs:
            marked_pages = [
                f"\n--- Page {doc.metadata.get('page', i) + 1} ---\n{doc.page_content}"
                for i, doc in enumerate(docs)
            ]
            return [
                Document(
                    page_content="\n".join(marked_pages), metadata=docs[0].metadata
                )
            ]

        return docs

    elif ingestion_mode == "Markdown / Structure-First (PyMuPDF4LLM)":
        try:
            import pymupdf4llm
        except ImportError:
            st.error("Missing package. Run: `python -m pip install pymupdf4llm`")
            st.stop()

        md_text = pymupdf4llm.to_markdown(tmp_path)
        return [Document(page_content=md_text, metadata={"source": tmp_path})]

    elif ingestion_mode == "Element-Based Layout (Unstructured)":
        try:
            from langchain_community.document_loaders import UnstructuredPDFLoader
        except ImportError:
            st.error(
                "Missing package. Run: `python -m pip install unstructured[pdf]`"
            )
            st.stop()

        loader = UnstructuredPDFLoader(tmp_path, mode="elements")
        docs = loader.load()
        filtered_docs = [
            d
            for d in docs
            if d.metadata.get("category") not in ["Header", "Footer"]
        ]
        return filtered_docs if filtered_docs else docs

    elif ingestion_mode == "Multimodal / Vision-First (Gemini Vision)":
        try:
            import fitz  # PyMuPDF
        except ImportError:
            st.error("Missing package. Run: `python -m pip install pymupdf`")
            st.stop()

        vision_llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash", temperature=0.1
        )
        pdf_doc = fitz.open(tmp_path)
        docs = []

        for page_num in range(len(pdf_doc)):
            page = pdf_doc[page_num]
            pix = page.get_pixmap(dpi=150)
            img_b64 = base64.b64encode(pix.tobytes("png")).decode("utf-8")

            msg = HumanMessage(
                content=[
                    {
                        "type": "text",
                        "text": (
                            "Transcribe all text, tables (in Markdown format), and"
                            " describe any charts, diagrams, or visual figures on"
                            " this page accurately."
                        ),
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{img_b64}"},
                    },
                ]
            )
            response = vision_llm.invoke([msg])
            docs.append(
                Document(
                    page_content=response.content,
                    metadata={"source": tmp_path, "page": page_num},
                )
            )
        return docs


def build_sentence_window_chunks(docs, window_size):
    """Indexes single sentences while storing +/- window_size sentences in metadata."""
    chunks = []
    for doc in docs:
        sentences = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+", doc.page_content)
            if s.strip()
        ]
        if not sentences:
            continue
        for idx, sentence in enumerate(sentences):
            start = max(0, idx - window_size)
            end = min(len(sentences), idx + window_size + 1)
            window_text = " ".join(sentences[start:end])
            meta = dict(doc.metadata)
            meta["window_context"] = window_text
            chunks.append(Document(page_content=sentence, metadata=meta))
    return chunks


def build_agentic_proposition_chunks(docs):
    """Uses Gemini Flash to decompose sections into standalone atomic propositions."""
    prop_llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.0)
    pre_splitter = RecursiveCharacterTextSplitter(
        chunk_size=2500, chunk_overlap=200
    )
    sections = pre_splitter.split_documents(docs)

    proposition_chunks = []
    for sec in sections:
        prompt = (
            "Break down the following text into clear, standalone factual"
            " propositions (atomic facts). Resolve all pronouns (he, she, it,"
            " they, this) to the exact entity names so each statement makes"
            " complete sense on its own. Output one proposition per line"
            " without numbering or bullets.\n\n"
            f"Text:\n{sec.page_content}"
        )
        result = prop_llm.invoke(prompt).content.strip()
        for line in result.splitlines():
            clean_line = line.strip("-•* ").strip()
            if clean_line:
                proposition_chunks.append(
                    Document(page_content=clean_line, metadata=dict(sec.metadata))
                )
    return proposition_chunks if proposition_chunks else sections


def apply_contextual_enrichment(chunks):
    """Prepends a brief document-level situational summary to each chunk."""
    if not chunks:
        return chunks

    doc_preview = "\n".join(c.page_content for c in chunks)[:4000]
    enricher_llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash", temperature=0.0
    )

    enriched_chunks = []
    for chunk in chunks:
        prompt = (
            f"<document_preview>\n{doc_preview}\n</document_preview>\n\n"
            f"<chunk>\n{chunk.page_content}\n</chunk>\n\n"
            "Give a short, 1-2 sentence context explaining what this chunk is"
            " about and how it fits into the overall document. Answer ONLY with"
            " the context."
        )
        context_prefix = enricher_llm.invoke(prompt).content.strip()
        enriched_text = f"[Context: {context_prefix}]\n\n{chunk.page_content}"
        enriched_chunks.append(
            Document(page_content=enriched_text, metadata=chunk.metadata)
        )

    return enriched_chunks


def build_faiss_ivf_index(chunks, embeddings, output_dim):
    """Builds a clustered FAISS IndexIVFFlat when enough chunks exist, else falls back to Flat."""
    try:
        import faiss
        import numpy as np
        from langchain_community.docstore.in_memory import InMemoryDocstore
    except ImportError:
        return FAISS.from_documents(documents=chunks, embedding=embeddings)

    texts = [c.page_content for c in chunks]
    vectors = np.array(embeddings.embed_documents(texts), dtype="float32")
    num_vectors = len(vectors)

    if num_vectors < 10:
        return FAISS.from_documents(documents=chunks, embedding=embeddings)

    nlist = max(2, min(int(num_vectors**0.5), num_vectors // 2))
    quantizer = faiss.IndexFlatL2(output_dim)
    index = faiss.IndexIVFFlat(quantizer, output_dim, nlist, faiss.METRIC_L2)
    index.train(vectors)
    index.add(vectors)
    index.nprobe = max(1, min(4, nlist))

    docstore = InMemoryDocstore()
    index_to_docstore_id = {}
    for i, doc in enumerate(chunks):
        doc_id = str(uuid.uuid4())
        docstore.add({doc_id: doc})
        index_to_docstore_id[i] = doc_id

    return FAISS(
        embedding_function=embeddings,
        index=index,
        docstore=docstore,
        index_to_docstore_id=index_to_docstore_id,
    )


def build_multivector_summary_index(chunks, embeddings, distance_metric):
    """Indexes LLM summaries of each chunk in Chroma while storing full chunks in DocStore."""
    summary_llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.0)
    vectorstore = Chroma(
        collection_name=f"mv_summaries_{uuid.uuid4().hex[:8]}",
        embedding_function=embeddings,
        collection_metadata={"hnsw:space": distance_metric},
    )
    byte_store = InMemoryByteStore()
    id_key = "doc_id"

    retriever = MultiVectorRetriever(
        vectorstore=vectorstore,
        byte_store=byte_store,
        id_key=id_key,
    )

    doc_ids = [str(uuid.uuid4()) for _ in chunks]
    summary_docs = []
    for i, chunk in enumerate(chunks):
        summary = summary_llm.invoke(
            "Summarize the key facts, entities, and concepts in this passage in"
            f" 2-3 dense sentences for search indexing:\n\n{chunk.page_content}"
        ).content.strip()
        meta = dict(chunk.metadata)
        meta[id_key] = doc_ids[i]
        summary_docs.append(Document(page_content=summary, metadata=meta))

    retriever.vectorstore.add_documents(summary_docs)
    retriever.docstore.mset(list(zip(doc_ids, chunks)))
    return retriever


# --- Cached Indexing Function ---
@st.cache_resource(show_spinner="Ingesting, Chunking & Indexing PDF...")
def build_pipeline(
    file_bytes,
    ingestion_mode,
    contextual_enrichment,
    clean_whitespace,
    chunk_strategy,
    chunk_size,
    chunk_overlap,
    parent_chunk_size,
    sentence_window_size,
    semantic_breakpoint,
    code_language,
    embedding_model,
    output_dim,
    indexing_strategy,
    distance_metric,
):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(file_bytes)
        tmp_path = tmp_file.name

    try:
        # 1. Ingestion
        docs = load_documents(tmp_path, ingestion_mode, clean_whitespace)

        # 2. Embeddings
        embeddings = GoogleGenerativeAIEmbeddings(
            model=embedding_model,
            output_dimensionality=output_dim,
        )

        # 3A. Hierarchical (Parent-Child) Pipeline
        if chunk_strategy == "Hierarchical (Parent-Child)":
            parent_splitter = RecursiveCharacterTextSplitter(
                chunk_size=parent_chunk_size, chunk_overlap=200
            )
            child_splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size, chunk_overlap=chunk_overlap
            )
            vectorstore = Chroma(
                collection_name=f"parent_child_{uuid.uuid4().hex[:8]}",
                embedding_function=embeddings,
                collection_metadata={"hnsw:space": distance_metric},
            )
            docstore = InMemoryStore()
            retriever = ParentDocumentRetriever(
                vectorstore=vectorstore,
                docstore=docstore,
                child_splitter=child_splitter,
                parent_splitter=parent_splitter,
            )
            retriever.add_documents(docs)
            child_count = vectorstore._collection.count()
            return {
                "mode": "parent_child",
                "retriever": retriever,
                "chunks": [],
                "embeddings": embeddings,
                "count": child_count,
            }

        # 3B. Standard & Advanced Chunking Pipelines
        if chunk_strategy == "Recursive Character (Recommended)":
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size, chunk_overlap=chunk_overlap
            )
            chunks = splitter.split_documents(docs)

        elif chunk_strategy == "Markdown Header + Recursive":
            headers_to_split_on = [
                ("#", "Header 1"),
                ("##", "Header 2"),
                ("###", "Header 3"),
            ]
            md_splitter = MarkdownHeaderTextSplitter(
                headers_to_split_on=headers_to_split_on
            )
            md_docs = []
            for d in docs:
                splits = md_splitter.split_text(d.page_content)
                for s in splits:
                    s.metadata.update(d.metadata)
                md_docs.extend(splits)
            rec_splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size, chunk_overlap=chunk_overlap
            )
            chunks = rec_splitter.split_documents(md_docs if md_docs else docs)

        elif chunk_strategy == "Semantic Chunking (Topic-Shift)":
            try:
                from langchain_experimental.text_splitter import SemanticChunker
            except ImportError:
                st.error(
                    "Missing package. Run: `python -m pip install"
                    " langchain-experimental`"
                )
                st.stop()

            sem_splitter = SemanticChunker(
                embeddings,
                breakpoint_threshold_type=semantic_breakpoint,
            )
            chunks = sem_splitter.split_documents(docs)

        elif chunk_strategy == "Sentence-Window Chunking":
            chunks = build_sentence_window_chunks(docs, sentence_window_size)

        elif chunk_strategy == "Token-Based (Tiktoken)":
            try:
                splitter = TokenTextSplitter(
                    chunk_size=chunk_size, chunk_overlap=chunk_overlap
                )
            except Exception:
                splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
                    chunk_size=chunk_size, chunk_overlap=chunk_overlap
                )
            chunks = splitter.split_documents(docs)

        elif chunk_strategy == "Agentic / Proposition (LLM Atomic Facts)":
            chunks = build_agentic_proposition_chunks(docs)

        elif chunk_strategy == "Code / Syntax-Aware (Python/Markdown/HTML)":
            lang_map = {
                "python": Language.PYTHON,
                "markdown": Language.MARKDOWN,
                "html": Language.HTML,
                "js": Language.JS,
                "java": Language.JAVA,
                "cpp": Language.CPP,
                "go": Language.GO,
            }
            splitter = RecursiveCharacterTextSplitter.from_language(
                language=lang_map[code_language],
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            chunks = splitter.split_documents(docs)

        elif chunk_strategy == "Fixed Character":
            splitter = CharacterTextSplitter(
                separator="\n", chunk_size=chunk_size, chunk_overlap=chunk_overlap
            )
            chunks = splitter.split_documents(docs)

        else:  # Page-Level (No Splitting)
            chunks = docs

        # Optional Contextual Enrichment before embedding
        if contextual_enrichment:
            chunks = apply_contextual_enrichment(chunks)

        # 4. Indexing Architectures
        if indexing_strategy == "Multi-Vector Summary Index (Chroma + DocStore)":
            mv_retriever = build_multivector_summary_index(
                chunks, embeddings, distance_metric
            )
            return {
                "mode": "multivector",
                "retriever": mv_retriever,
                "chunks": chunks,
                "embeddings": embeddings,
                "count": len(chunks),
            }

        if indexing_strategy == "Exact Flat Dense Index (FAISS Flat)":
            vectorstore = FAISS.from_documents(documents=chunks, embedding=embeddings)
        elif indexing_strategy == "Clustered IVF Dense Index (FAISS IVF)":
            vectorstore = build_faiss_ivf_index(chunks, embeddings, output_dim)
        else:
            vectorstore = Chroma.from_documents(
                documents=chunks,
                embedding=embeddings,
                collection_name=f"std_index_{uuid.uuid4().hex[:8]}",
                collection_metadata={"hnsw:space": distance_metric},
            )

        return {
            "mode": "vectorstore",
            "vectorstore": vectorstore,
            "chunks": chunks,
            "embeddings": embeddings,
            "count": len(chunks),
        }
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


# --- Dynamic Retrieval Execution ---
def deduplicate_docs(docs):
    """Preserves order while removing identical document chunks."""
    seen = set()
    unique = []
    for d in docs:
        key = d.metadata.get("window_context", d.page_content)
        if key not in seen:
            seen.add(key)
            unique.append(d)
    return unique


def rerank_with_gemini(query, docs, top_k, llm):
    """Scores candidate chunks 1-10 using Gemini Flash and returns the top_k highest."""
    if len(docs) <= top_k:
        return docs

    scored = []
    for doc in docs:
        content = doc.metadata.get("window_context", doc.page_content)
        prompt = (
            "Rate on a scale from 1 to 10 how relevant the following passage is"
            " to answering the user's question. Output ONLY a single integer"
            " between 1 and 10.\n\n"
            f"Question: {query}\n\n"
            f"Passage:\n{content[:2000]}"
        )
        raw_score = llm.invoke(prompt).content.strip()
        match = re.search(r"\b(10|[1-9])\b", raw_score)
        score = int(match.group(1)) if match else 5
        scored.append((score, doc))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [doc for _, doc in scored[:top_k]]


def build_retriever_callable(
    pipeline_data,
    retrieval_strategy,
    dense_search_type,
    hybrid_alpha,
    top_k,
    score_threshold,
    use_reranker,
    query_llm,
):
    """Returns a callable(query) -> list[Document] implementing the chosen retrieval strategy."""
    fetch_k = top_k * 3 if use_reranker else top_k
    mode = pipeline_data["mode"]

    # Special Index Retrievers (Parent-Child or Multi-Vector Summary)
    if mode in ["parent_child", "multivector"]:
        base_retriever = pipeline_data["retriever"]
        base_retriever.search_kwargs = {"k": fetch_k}

        def special_retrieve(query):
            docs = deduplicate_docs(base_retriever.invoke(query))
            return (
                rerank_with_gemini(query, docs, top_k, query_llm)
                if use_reranker
                else docs[:top_k]
            )

        return special_retrieve

    vectorstore = pipeline_data["vectorstore"]
    chunks = pipeline_data["chunks"]
    embeddings = pipeline_data["embeddings"]

    # Configure base vector retriever
    search_kwargs = {"k": fetch_k}
    active_search_type = (
        dense_search_type
        if retrieval_strategy == "Dense Vector Search (Standard)"
        else "similarity"
    )
    if active_search_type == "mmr":
        search_kwargs["fetch_k"] = max(fetch_k * 3, 12)
    elif active_search_type == "similarity_score_threshold":
        search_kwargs["score_threshold"] = score_threshold

    dense_retriever = vectorstore.as_retriever(
        search_type=active_search_type,
        search_kwargs=search_kwargs,
    )

    def retrieve(query):
        # 1. Hybrid Search (Dense Vector + BM25 Sparse Keyword via RRF)
        if retrieval_strategy == "Hybrid Search (Dense + BM25 Keyword)" and chunks:
            bm25 = BM25Retriever.from_documents(chunks)
            bm25.k = fetch_k
            ensemble = EnsembleRetriever(
                retrievers=[dense_retriever, bm25],
                weights=[hybrid_alpha, round(1.0 - hybrid_alpha, 2)],
            )
            docs = ensemble.invoke(query)

        # 2. Multi-Query Expansion
        elif retrieval_strategy == "Multi-Query Expansion (LLM Query Variations)":
            mq_prompt = (
                "Generate 3 different search queries to find relevant information"
                " in a document for the user's question. Vary wording, synonyms,"
                " and angles. Output one query per line without numbering.\n\n"
                f"Original Question: {query}"
            )
            variations = [
                q.strip("-•* ").strip()
                for q in query_llm.invoke(mq_prompt).content.splitlines()
                if q.strip()
            ][:3]
            all_queries = [query] + variations
            docs = []
            for q in all_queries:
                docs.extend(dense_retriever.invoke(q))

        # 3. HyDE (Hypothetical Document Embeddings)
        elif retrieval_strategy == "HyDE (Hypothetical Document Embeddings)":
            hyde_prompt = (
                "Write a concise, factual 1-paragraph passage that directly answers"
                " the following question as if excerpted from an authoritative"
                " document:\n\n"
                f"Question: {query}"
            )
            hypothetical_doc = query_llm.invoke(hyde_prompt).content.strip()
            hypo_vector = embeddings.embed_query(hypothetical_doc)
            docs = vectorstore.similarity_search_by_vector(hypo_vector, k=fetch_k)

        # 4. Step-Back Prompting (Specific + High-Level Principle Context)
        elif retrieval_strategy == "Step-Back Prompting (Broad + Specific Context)":
            sb_prompt = (
                "Rewrite the following specific question into a broader, more"
                " general conceptual question that covers the underlying principles"
                " or background context needed to answer it. Output ONLY the"
                " step-back question.\n\n"
                f"Specific Question: {query}"
            )
            step_back_query = query_llm.invoke(sb_prompt).content.strip()
            docs = dense_retriever.invoke(query) + dense_retriever.invoke(
                step_back_query
            )

        # 5. Standard Dense Vector Search
        else:
            docs = dense_retriever.invoke(query)

        docs = deduplicate_docs(docs)
        if use_reranker:
            return rerank_with_gemini(query, docs, top_k, query_llm)
        return docs[:top_k]

    return retrieve


# ==============================================================================
# PAGE 1: SETUP & RAG STRATEGY CONFIGURATION PAGE
# ==============================================================================
def render_setup_page():
    st.title("⚙️ RAG Pipeline Setup")
    st.markdown(
        "Configure your API credentials, upload your PDF, and select your"
        " Ingestion, Chunking, Embedding, Indexing, and Retrieval strategies"
        " before launching the chatbot."
    )
    st.divider()

    # Section 1: Credentials & Document Upload
    st.subheader("1. Credentials & Document Upload")
    col_key, col_file = st.columns(2)
    with col_key:
        api_key = st.text_input(
            "Google Gemini API Key *",
            value=st.session_state.rag_config.get("api_key", ""),
            type="password",
            placeholder="AIzaSy...",
        )
    with col_file:
        uploaded_file = st.file_uploader(
            "Upload a PDF Document *",
            type=["pdf"],
        )

    st.divider()
    st.subheader("2. RAG Pipeline Architecture")

    col_left, col_right = st.columns(2, gap="large")

    # Left Column: Ingestion, Chunking, Embedding
    with col_left:
        with st.container(border=True):
            st.markdown("#### 📥 Ingestion Settings")
            ingestion_mode = st.selectbox(
                "PDF Parsing Mode",
                [
                    "Page-by-Page (Default)",
                    "Single Merged Document",
                    "Merged with Inline Page Markers",
                    "Markdown / Structure-First (PyMuPDF4LLM)",
                    "Element-Based Layout (Unstructured)",
                    "Multimodal / Vision-First (Gemini Vision)",
                ],
                help=(
                    "Choose how raw PDF pages, layouts, tables, or scanned images"
                    " are extracted before chunking."
                ),
            )
            contextual_enrichment = st.checkbox(
                "Contextual Enrichment (Prepend LLM chunk summary)",
                value=False,
                help=(
                    "Uses Gemini Flash to prepend document-level context to each"
                    " chunk before embedding (slower ingestion, higher accuracy)."
                ),
            )
            clean_whitespace = st.checkbox(
                "Normalize extra whitespace/newlines",
                value=True,
                disabled=(
                    ingestion_mode == "Markdown / Structure-First (PyMuPDF4LLM)"
                ),
                help=(
                    "Automatically disabled for Markdown to preserve table/header"
                    " formatting."
                ),
            )

        with st.container(border=True):
            st.markdown("#### ✂️ Chunking Strategy")
            chunk_strategy = st.selectbox(
                "Splitter Type",
                [
                    "Recursive Character (Recommended)",
                    "Hierarchical (Parent-Child)",
                    "Markdown Header + Recursive",
                    "Semantic Chunking (Topic-Shift)",
                    "Sentence-Window Chunking",
                    "Token-Based (Tiktoken)",
                    "Agentic / Proposition (LLM Atomic Facts)",
                    "Code / Syntax-Aware (Python/Markdown/HTML)",
                    "Fixed Character",
                    "Page-Level (No Splitting)",
                ],
            )

            is_no_split = chunk_strategy == "Page-Level (No Splitting)"
            is_parent_child = chunk_strategy == "Hierarchical (Parent-Child)"
            is_semantic = chunk_strategy == "Semantic Chunking (Topic-Shift)"
            is_sentence_window = chunk_strategy == "Sentence-Window Chunking"
            is_token_based = chunk_strategy == "Token-Based (Tiktoken)"
            is_agentic = (
                chunk_strategy == "Agentic / Proposition (LLM Atomic Facts)"
            )
            is_code_aware = (
                chunk_strategy == "Code / Syntax-Aware (Python/Markdown/HTML)"
            )

            uses_standard_size = not (
                is_no_split or is_semantic or is_sentence_window or is_agentic
            )

            size_label = (
                "Chunk Size (tokens)"
                if is_token_based
                else "Child / Standard Chunk Size (chars)"
            )
            overlap_label = (
                "Chunk Overlap (tokens)"
                if is_token_based
                else "Child / Standard Overlap (chars)"
            )

            c_size, c_over = st.columns(2)
            with c_size:
                chunk_size = st.slider(
                    size_label,
                    min_value=100 if is_token_based else 200,
                    max_value=2048 if is_token_based else 4000,
                    value=256 if is_token_based else (400 if is_parent_child else 1000),
                    step=32 if is_token_based else 100,
                    disabled=not uses_standard_size,
                )
            with c_over:
                chunk_overlap = st.slider(
                    overlap_label,
                    min_value=0,
                    max_value=512 if is_token_based else 1000,
                    value=32 if is_token_based else (50 if is_parent_child else 200),
                    step=16 if is_token_based else 50,
                    disabled=not uses_standard_size,
                )

            parent_chunk_size = st.slider(
                "Parent Chunk Size (chars)",
                min_value=1000,
                max_value=8000,
                value=2000,
                step=250,
                disabled=not is_parent_child,
                help="Larger context window returned to the LLM when a child chunk matches.",
            )
            sentence_window_size = st.slider(
                "Sentence Window (+/- neighboring sentences)",
                min_value=1,
                max_value=6,
                value=2,
                step=1,
                disabled=not is_sentence_window,
                help="Indexes individual sentences, then expands each match by N sentences before and after.",
            )
            semantic_breakpoint = st.selectbox(
                "Semantic Breakpoint Threshold Type",
                ["percentile", "standard_deviation", "interquartile"],
                disabled=not is_semantic,
                help="Controls how sharp a topic shift must be to trigger a new semantic chunk.",
            )
            code_language = st.selectbox(
                "Syntax Language",
                ["python", "markdown", "html", "js", "java", "cpp", "go"],
                disabled=not is_code_aware,
                help="Splits along language-specific syntax boundaries (classes, functions, tags).",
            )

        with st.container(border=True):
            st.markdown("#### 🧠 Embedding Model")
            e_mod, e_dim = st.columns(2)
            with e_mod:
                embedding_model = st.selectbox(
                    "Google Embedding Model",
                    ["gemini-embedding-001", "models/gemini-embedding-001"],
                )
            with e_dim:
                output_dim = st.selectbox(
                    "Vector Dimensions",
                    options=[768, 1536, 3072],
                    index=0,
                    help="Lower dimensions use less memory and search faster.",
                )

    # Right Column: Indexing & Retrieval
    with col_right:
        with st.container(border=True):
            st.markdown("#### 🗄️ Indexing Strategy")
            indexing_strategy = st.selectbox(
                "Index Architecture",
                [
                    "Standard Dense Index (Chroma HNSW)",
                    "Exact Flat Dense Index (FAISS Flat)",
                    "Clustered IVF Dense Index (FAISS IVF)",
                    "Multi-Vector Summary Index (Chroma + DocStore)",
                    "Dual Dense + Sparse Lexical Index (Hybrid Ready)",
                ],
                disabled=is_parent_child,
                help=(
                    "Choose how vectors and keywords are structured in memory. "
                    "Parent-Child chunking automatically uses Chroma + InMemoryStore."
                ),
            )
            distance_metric = st.selectbox(
                "Similarity Metric (Chroma)",
                ["cosine", "l2", "ip"],
                disabled=(
                    "Chroma" not in indexing_strategy
                    and "Dual" not in indexing_strategy
                    and not is_parent_child
                ),
            )

        with st.container(border=True):
            st.markdown("#### 🔍 Retrieval Strategy")
            retrieval_strategy = st.selectbox(
                "Retrieval Pipeline",
                [
                    "Dense Vector Search (Standard)",
                    "Hybrid Search (Dense + BM25 Keyword)",
                    "Multi-Query Expansion (LLM Query Variations)",
                    "HyDE (Hypothetical Document Embeddings)",
                    "Step-Back Prompting (Broad + Specific Context)",
                ],
                disabled=(
                    is_parent_child
                    or indexing_strategy
                    == "Multi-Vector Summary Index (Chroma + DocStore)"
                ),
                help=(
                    "Defines how user queries are transformed and matched against"
                    " the index."
                ),
            )

            is_hybrid = (
                retrieval_strategy == "Hybrid Search (Dense + BM25 Keyword)"
            )
            is_dense_only = (
                retrieval_strategy == "Dense Vector Search (Standard)"
            )

            dense_search_type = st.selectbox(
                "Vector Search Algorithm",
                ["similarity", "mmr", "similarity_score_threshold"],
                disabled=(
                    not is_dense_only
                    or is_parent_child
                    or indexing_strategy
                    == "Multi-Vector Summary Index (Chroma + DocStore)"
                ),
                help="MMR balances relevance with diversity to avoid duplicate chunks.",
            )

            hybrid_alpha = st.slider(
                "Hybrid Weight (0 = Pure Keyword BM25, 1 = Pure Dense Vector)",
                min_value=0.0,
                max_value=1.0,
                value=0.6,
                step=0.1,
                disabled=not is_hybrid,
            )

            top_k = st.slider(
                "Top-K Final Chunks to Retrieve",
                min_value=1,
                max_value=15,
                value=4,
            )

            score_threshold = st.slider(
                "Minimum Relevance Score",
                min_value=0.0,
                max_value=1.0,
                value=0.5,
                step=0.05,
                disabled=(
                    dense_search_type != "similarity_score_threshold"
                    or not is_dense_only
                ),
            )

            use_reranker = st.checkbox(
                "LLM Relevance Re-Ranker (Post-Retrieval Compression)",
                value=False,
                help=(
                    "Over-fetches Top-K × 3 candidates and uses Gemini Flash to"
                    " score and keep only the highest-relevance chunks."
                ),
            )

    st.divider()

    # Submit Button
    if st.button(
        "🚀 Build Index & Start Chatbot",
        type="primary",
        use_container_width=True,
    ):
        if not api_key.strip():
            st.error("Please enter your Google Gemini API Key before submitting.")
        elif uploaded_file is None:
            st.error("Please upload a PDF document before submitting.")
        else:
            st.session_state.rag_config = {
                "api_key": api_key.strip(),
                "file_name": uploaded_file.name,
                "file_bytes": uploaded_file.getvalue(),
                "ingestion_mode": ingestion_mode,
                "contextual_enrichment": contextual_enrichment,
                "clean_whitespace": clean_whitespace,
                "chunk_strategy": chunk_strategy,
                "chunk_size": chunk_size,
                "chunk_overlap": chunk_overlap,
                "parent_chunk_size": parent_chunk_size,
                "sentence_window_size": sentence_window_size,
                "semantic_breakpoint": semantic_breakpoint,
                "code_language": code_language,
                "embedding_model": embedding_model,
                "output_dim": output_dim,
                "indexing_strategy": (
                    "Chroma + InMemoryStore (Parent-Child)"
                    if is_parent_child
                    else indexing_strategy
                ),
                "distance_metric": distance_metric,
                "retrieval_strategy": (
                    "Parent-Child Lookup"
                    if is_parent_child
                    else (
                        "Summary-to-Chunk Lookup"
                        if indexing_strategy
                        == "Multi-Vector Summary Index (Chroma + DocStore)"
                        else retrieval_strategy
                    )
                ),
                "dense_search_type": dense_search_type,
                "hybrid_alpha": hybrid_alpha,
                "top_k": top_k,
                "score_threshold": score_threshold,
                "use_reranker": use_reranker,
            }
            st.session_state.messages = []
            st.session_state.page = "chat"
            st.rerun()


# ==============================================================================
# PAGE 2: CHATBOT INTERFACE PAGE
# ==============================================================================
def render_chat_page():
    cfg = st.session_state.rag_config
    os.environ["GOOGLE_API_KEY"] = cfg["api_key"]

    # Header Bar with Close Chat & Fresh Setup Button
    header_col, action_col = st.columns([4, 1.5])
    with header_col:
        st.title(f"📄 Chatting with: {cfg['file_name']}")
    with action_col:
        st.write("")  # Vertical alignment spacing
        if st.button(
            "❌ Close Chat & New Setup",
            type="secondary",
            use_container_width=True,
        ):
            st.cache_resource.clear()
            st.session_state.messages = []
            st.session_state.rag_config = {}
            st.session_state.page = "setup"
            st.rerun()

    # Build or retrieve cached pipeline
    pipeline_data = build_pipeline(
        cfg["file_bytes"],
        cfg["ingestion_mode"],
        cfg["contextual_enrichment"],
        cfg["clean_whitespace"],
        cfg["chunk_strategy"],
        cfg["chunk_size"],
        cfg["chunk_overlap"],
        cfg["parent_chunk_size"],
        cfg["sentence_window_size"],
        cfg["semantic_breakpoint"],
        cfg["code_language"],
        cfg["embedding_model"],
        cfg["output_dim"],
        cfg["indexing_strategy"],
        cfg["distance_metric"],
    )

    # Compact Active Configuration Summary Banner
    with st.expander(
        f"✅ Active Pipeline Summary — {pipeline_data['count']} Indexed Chunks"
        " (Click to inspect settings)",
        expanded=False,
    ):
        s1, s2, s3 = st.columns(3)
        with s1:
            st.markdown(f"**Ingestion:** {cfg['ingestion_mode']}")
            st.markdown(
                f"**Contextual Enrichment:** {'Yes' if cfg['contextual_enrichment'] else 'No'}"
            )
            st.markdown(f"**Chunking:** {cfg['chunk_strategy']}")
        with s2:
            st.markdown(
                f"**Embedding:** `{cfg['embedding_model']}` ({cfg['output_dim']}d)"
            )
            st.markdown(f"**Indexing:** {cfg['indexing_strategy']}")
            st.markdown(f"**Distance Metric:** `{cfg['distance_metric']}`")
        with s3:
            st.markdown(f"**Retrieval:** {cfg['retrieval_strategy']}")
            st.markdown(f"**Top-K:** {cfg['top_k']}")
            st.markdown(
                f"**LLM Re-Ranker:** {'Enabled' if cfg['use_reranker'] else 'Disabled'}"
            )

        if st.button("🧹 Clear Conversation Messages Only"):
            st.session_state.messages = []
            st.rerun()

    st.divider()

    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2)
    helper_llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.0)

    retriever_fn = build_retriever_callable(
        pipeline_data=pipeline_data,
        retrieval_strategy=cfg["retrieval_strategy"],
        dense_search_type=cfg["dense_search_type"],
        hybrid_alpha=cfg["hybrid_alpha"],
        top_k=cfg["top_k"],
        score_threshold=cfg["score_threshold"],
        use_reranker=cfg["use_reranker"],
        query_llm=helper_llm,
    )

    def format_docs(docs):
        formatted = []
        seen_windows = set()
        for doc in docs:
            page_info = (
                f" (Page {doc.metadata['page'] + 1})" if "page" in doc.metadata else ""
            )
            content = doc.metadata.get("window_context", doc.page_content)
            if content in seen_windows:
                continue
            seen_windows.add(content)
            formatted.append(f"[Source{page_info}]\n{content}")
        return "\n\n---\n\n".join(formatted)

    system_prompt = (
        "You are a helpful assistant. Answer the user's question using ONLY the"
        " provided context below. Cite page numbers when available. If the"
        " answer is not in the context, say 'I cannot find that information in"
        " the uploaded document.'\n\nContext:\n{context}"
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{question}"),
    ])

    rag_chain = (
        {
            "context": RunnableLambda(retriever_fn) | format_docs,
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    # Render Chat History
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat Input
    if user_query := st.chat_input("Ask a question about your PDF..."):
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = rag_chain.invoke(user_query)
                st.markdown(response)

        st.session_state.messages.append(
            {"role": "assistant", "content": response}
        )


# --- App Router ---
if st.session_state.page == "setup" or not st.session_state.rag_config:
    render_setup_page()
else:
    render_chat_page()
