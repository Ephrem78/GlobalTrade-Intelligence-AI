import json
import re
import uuid
from pathlib import Path
from urllib.request import Request, urlopen

from qdrant_client import QdrantClient, models

PROJECT_ROOT = Path(__file__).resolve().parents[1]

COLLECTION_NAME = "globaltrade_research"
QDRANT_URL = "http://localhost:6333"
OLLAMA_URL = "http://localhost:11434/api/embed"
EMBEDDING_MODEL = "nomic-embed-text"

DOCUMENTS = [
    {
        "path": PROJECT_ROOT / "docs" / "V1_STRATEGY_DECISION.md",
        "document_type": "strategy_decision",
        "instrument": "XAU/USD",
    }
]

MAX_CHUNK_CHARS = 1200
OVERLAP_CHARS = 200
EMBEDDING_BATCH_SIZE = 16


def split_document(text):
    paragraphs = re.split(r"\n\s*\n", text.strip())
    chunks = []
    current = ""

    for paragraph in paragraphs:
        paragraph = paragraph.strip()

        if not paragraph:
            continue

        while len(paragraph) > MAX_CHUNK_CHARS:
            if current:
                chunks.append(current)
                current = ""

            chunks.append(paragraph[:MAX_CHUNK_CHARS])
            paragraph = paragraph[
                MAX_CHUNK_CHARS - OVERLAP_CHARS:
            ]

        if not paragraph:
            continue

        candidate = f"{current}\n\n{paragraph}" if current else paragraph

        if len(candidate) <= MAX_CHUNK_CHARS:
            current = candidate
        else:
            chunks.append(current)
            current = paragraph

    if current:
        chunks.append(current)

    return chunks


def generate_embeddings(texts):
    request_body = json.dumps({
        "model": EMBEDDING_MODEL,
        "input": texts,
    }).encode("utf-8")

    request = Request(
        OLLAMA_URL,
        data=request_body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urlopen(request, timeout=120) as response:
        result = json.loads(response.read().decode("utf-8"))

    embeddings = result["embeddings"]

    if len(embeddings) != len(texts):
        raise ValueError("Embedding count does not match input count.")

    for vector in embeddings:
        if len(vector) != 768:
            raise ValueError("Unexpected embedding dimensions.")

    return embeddings


def ingest_document(client, document):
    path = document["path"]

    if not path.is_file():
        raise FileNotFoundError(f"Document not found: {path}")

    text = path.read_text(encoding="utf-8")
    chunks = split_document(text)

    if not chunks:
        raise ValueError(f"No text chunks found in {path.name}")

    source = path.relative_to(PROJECT_ROOT).as_posix()
    title = path.stem

    print(f"\nDocument: {source}")
    print(f"Chunks created: {len(chunks)}")

    points = []

    for start in range(0, len(chunks), EMBEDDING_BATCH_SIZE):
        batch = chunks[start:start + EMBEDDING_BATCH_SIZE]
        embeddings = generate_embeddings(batch)

        for offset, (chunk, vector) in enumerate(
            zip(batch, embeddings)
        ):
            chunk_index = start + offset

            point_id = str(uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"{source}:{chunk_index}:{chunk}",
            ))

            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=vector,
                    payload={
                        "source": source,
                        "title": title,
                        "document_type": document["document_type"],
                        "instrument": document["instrument"],
                        "chunk_index": chunk_index,
                        "text": chunk,
                    },
                )
            )

    source_filter = models.Filter(
        must=[
            models.FieldCondition(
                key="source",
                match=models.MatchValue(value=source),
            )
        ]
    )

    # Replace previously indexed chunks from this document.
    client.delete(
        collection_name=COLLECTION_NAME,
        points_selector=models.FilterSelector(
            filter=source_filter
        ),
        wait=True,
    )

    client.upsert(
        collection_name=COLLECTION_NAME,
        points=points,
        wait=True,
    )

    print(f"Stored chunks: {len(points)}")


def main():
    client = QdrantClient(url=QDRANT_URL)

    collection = client.get_collection(COLLECTION_NAME)

    if collection.config.params.vectors.size != 768:
        raise ValueError("Qdrant collection has the wrong vector size.")

    for document in DOCUMENTS:
        ingest_document(client, document)

    total = client.count(
        collection_name=COLLECTION_NAME,
        exact=True,
    ).count

    print(f"\nTotal points in collection: {total}")
    print("Document ingestion completed.")


if __name__ == "__main__":
    main()
