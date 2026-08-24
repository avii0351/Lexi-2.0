import uuid
from pathlib import Path
from pypdf import PdfReader
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)

from ytrag.config import (
    DOCS_COLLECTION,
    DOCS_DIR,
    QDRANT_URL,
    REFUSAL,
    TOP_K,
    UPSERT_BATCH,
)
from ytrag.embed import get_embedder
from ytrag.index import get_client
from ytrag.answer import _chat, _CITATION_RE

# Deterministic namespace for hashing doc page IDs
DOC_NAMESPACE = uuid.UUID("3d8204c2-0e9e-4e4b-a7e8-e9fca2f1f50a")
DOC_REFUSAL = "Ye topic documents me cover nahi hua."


def collection_name() -> str:
    """e.g. 'lexi_documents_1024'."""
    return f"{DOCS_COLLECTION}_{get_embedder().dim}"


def ensure_doc_collection() -> str:
    """Create the document collection in Qdrant if it doesn't exist."""
    client = get_client()
    name = collection_name()

    if not client.collection_exists(name):
        client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(
                size=get_embedder().dim,
                distance=Distance.COSINE,
            ),
        )
        if QDRANT_URL:
            client.create_payload_index(
                collection_name=name,
                field_name="filename",
                field_schema=PayloadSchemaType.KEYWORD,
            )
    return name


def index_pdf(filename: str) -> int:
    """Extract pages from a PDF, embed them, and upsert them to Qdrant.

    Returns the number of pages successfully indexed.
    """
    file_path = DOCS_DIR / filename
    if not file_path.exists():
        raise FileNotFoundError(f"File {filename} does not exist in document repository.")

    reader = PdfReader(file_path)
    name = ensure_doc_collection()
    client = get_client()
    embedder = get_embedder()

    points = []
    # Extract and clean text for each page
    pages_data = []
    for i, page in enumerate(reader.pages):
        page_num = i + 1
        text = page.extract_text() or ""
        text = text.strip()
        # Skip completely empty pages
        if len(text.split()) < 5:
            continue
        pages_data.append((page_num, text))

    if not pages_data:
        return 0

    # Batch embedding and upserting
    for start in range(0, len(pages_data), UPSERT_BATCH):
        batch = pages_data[start : start + UPSERT_BATCH]
        texts = [text for _, text in batch]
        vectors = embedder.embed_documents(texts)

        batch_points = []
        for (page_num, text), vector in zip(batch, vectors):
            doc_id = f"{filename}:{page_num}"
            point_id = str(uuid.uuid5(DOC_NAMESPACE, doc_id))
            payload = {
                "doc_id": doc_id,
                "filename": filename,
                "page_num": page_num,
                "text": text,
            }
            batch_points.append(
                PointStruct(id=point_id, vector=vector, payload=payload)
            )

        client.upsert(collection_name=name, points=batch_points, wait=True)

    return len(pages_data)


def search_documents(
    query: str, top_k: int = TOP_K, filename: str | None = None
) -> list[dict]:
    """Search for relevant pages in uploaded documents."""
    client = get_client()
    name = collection_name()
    if not client.collection_exists(name):
        return []

    embedder = get_embedder()
    vector = embedder.embed_query(query)

    query_filter = None
    if filename:
        query_filter = Filter(
            must=[FieldCondition(key="filename", match=MatchValue(value=filename))]
        )

    results = client.query_points(
        collection_name=name,
        query=vector,
        limit=top_k,
        with_payload=True,
        query_filter=query_filter,
    ).points

    hits = []
    for point in results:
        payload = point.payload or {}
        distance = 1.0 - float(point.score)
        hits.append(
            {
                "filename": payload.get("filename", ""),
                "page_num": int(payload.get("page_num", 0)),
                "text": payload.get("text", ""),
                "preview": payload.get("text", "")[:240].strip().replace("\n", " "),
                "distance": round(distance, 4),
            }
        )
    return hits


def delete_document(filename: str) -> None:
    """Delete document file and remove its indexed pages from Qdrant."""
    client = get_client()
    name = collection_name()

    if client.collection_exists(name):
        client.delete(
            collection_name=name,
            points_selector=Filter(
                must=[FieldCondition(key="filename", match=MatchValue(value=filename))]
            ),
            wait=True,
        )

    file_path = DOCS_DIR / filename
    if file_path.exists():
        file_path.unlink()


def list_documents() -> list[dict]:
    """List all PDFs in the documents folder with page count details."""
    docs = []
    for path in DOCS_DIR.glob("*.pdf"):
        try:
            reader = PdfReader(path)
            pages = len(reader.pages)
        except Exception:
            pages = 0

        docs.append(
            {
                "filename": path.name,
                "size_bytes": path.stat().st_size,
                "pages": pages,
            }
        )
    return sorted(docs, key=lambda d: d["filename"])


def answer_documents(question: str, top_k: int = TOP_K) -> dict:
    """Retrieve relevant pages and construct an LLM-grounded explanation."""
    hits = search_documents(question, top_k=top_k)
    if not hits:
        return {"answer": DOC_REFUSAL, "citations": [], "grounded": False}

    # Format the prompt
    context_blocks = []
    for i, hit in enumerate(hits, start=1):
        context_blocks.append(
            f'[{i}] Document: "{hit["filename"]}" Page: {hit["page_num"]}\n{hit["text"]}'
        )
    context = "\n\n".join(context_blocks)

    system_prompt = f"""You are answering using ONLY the document excerpts below.
Rules:
- Answer only from the excerpts. If they don't cover it, say exactly:
  "{DOC_REFUSAL}"
- Cite with [1], [2] inline, using the excerpt numbers given below.
- Match the language of the question (Hinglish question -> Hinglish answer).
- 4-6 sentences max.
- Never invent a page number or a document name."""

    user_prompt = f"EXCERPTS\n{context}\n\nQUESTION: {question}"
    text = _chat(system_prompt, user_prompt)

    if DOC_REFUSAL.lower() in text.lower():
        return {"answer": DOC_REFUSAL, "citations": [], "grounded": False}

    # Filter and renumber citations
    order = []
    for match in _CITATION_RE.finditer(text):
        idx = int(match.group(1))
        if 1 <= idx <= len(hits) and idx not in order:
            order.append(idx)

    if not order:
        return {"answer": text, "citations": [], "grounded": False}

    remap = {old: new for new, old in enumerate(order, start=1)}
    rewritten_text = _CITATION_RE.sub(
        lambda m: f"[{remap[int(m.group(1))]}]" if int(m.group(1)) in remap else "",
        text,
    )

    citations = []
    for old in order:
        hit = hits[old - 1]
        citations.append(
            {
                "filename": hit["filename"],
                "page_num": hit["page_num"],
                "distance": hit["distance"],
            }
        )

    return {
        "answer": rewritten_text,
        "citations": citations,
        "grounded": True,
    }
