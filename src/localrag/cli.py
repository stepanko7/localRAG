import argparse
import hashlib
import os
import posixpath
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from urllib.parse import unquote
import httpx
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.http.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchAny,
    MatchValue,
    PayloadSchemaType,
    SparseIndexParams,
    SparseVectorParams,
    VectorParams,
)

import ebooklib
from ebooklib import epub
from bs4 import BeautifulSoup
from pypdf import PdfReader
from langchain_core.documents import Document

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore, RetrievalMode, SparseEmbeddings, SparseVector
from langchain_openrouter import ChatOpenRouter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

COLLECTION_NAME = "local_docs_rag_bgem3"
DEFAULT_BGE_M3_URL = "http://localhost:7997"
DEFAULT_QDRANT_URL = "http://localhost:6333"
VECTOR_SIZE = 1024  # BGE-M3 dense vector dimension
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
DEFAULT_TOP_K = 5
QDRANT_TIMEOUT = 120  # seconds; default gRPC timeout (5s) is too tight for bulk upserts
RAG_SYSTEM_PROMPT = (
    "You are a helpful research assistant. Answer the user's question using ONLY "
    "the provided context excerpts. Cite the source filename (and page if available). "
    "If the answer is not in the context, say you don't know.\n\nContext:\n{context}"
)


class FastAPIBGEM3Client:
    """HTTP client that fetches dense + sparse vectors in a single /embeddings call."""

    def __init__(self, base_url: str = DEFAULT_BGE_M3_URL, batch_size: int = 32, timeout: float = 120.0):
        self.base_url = base_url.rstrip("/")
        self.batch_size = batch_size
        self.client = httpx.Client(base_url=self.base_url, timeout=timeout)
        self._last_key: str | None = None
        self._last_result: list[dict] | None = None

    def check_health(self):
        resp = self.client.get("/health")
        resp.raise_for_status()
        print(f"Connected to BGE-M3 server: {resp.json()}")

    @staticmethod
    def _batch_key(texts: list[str]) -> str:
        hasher = hashlib.blake2b(digest_size=16)
        for t in texts:
            hasher.update(t.encode("utf-8", errors="replace"))
            hasher.update(b"\x00")
        return hasher.hexdigest()

    def embed_both(self, texts: list[str]) -> list[dict]:
        """Returns cached dense+sparse result if already computed for this exact batch."""
        if not texts:
            return []

        key = self._batch_key(texts)
        if key == self._last_key and self._last_result is not None:
            return self._last_result

        all_items = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            resp = self.client.post(
                "/embeddings",
                json={
                    "input": batch,
                    "return_dense": True,
                    "return_sparse": True,
                    "return_colbert": False,
                },
            )
            resp.raise_for_status()
            all_items.extend(resp.json()["data"])

        self._last_key = key
        self._last_result = all_items
        return all_items


class BGEM3DenseEmbeddings(Embeddings):
    def __init__(self, api: FastAPIBGEM3Client):
        self.api = api

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [item["dense"] for item in self.api.embed_both(texts)]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class BGEM3SparseEmbeddings(SparseEmbeddings):
    def __init__(self, api: FastAPIBGEM3Client):
        self.api = api

    def embed_documents(self, texts: list[str]) -> list[SparseVector]:
        return [
            SparseVector(
                indices=item["sparse"]["indices"],
                values=item["sparse"]["values"],
            )
            for item in self.api.embed_both(texts)
        ]

    def embed_query(self, text: str) -> SparseVector:
        return self.embed_documents([text])[0]


def get_qdrant_client(url: str, api_key: str | None) -> QdrantClient:
    client = QdrantClient(
        url=url,
        api_key=api_key,
        prefer_grpc=True,
        timeout=QDRANT_TIMEOUT,
    )
    # Verify Qdrant container is reachable on startup
    client.get_collections()
    print(f"Connected to Qdrant service at: {url}")
    return client


def compute_file_hash(file_path: Path) -> str:
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def get_indexed_files(client: QdrantClient) -> dict[str, str | None]:
    """Uses Qdrant's Facet API to list unique sources and fetch 1 hash per file."""
    facet_res = client.facet(
        collection_name=COLLECTION_NAME,
        key="metadata.source",
        limit=100_000,
    )

    indexed: dict[str, str | None] = {}
    for hit in facet_res.hits:
        src = str(hit.value)
        points, _ = client.scroll(
            collection_name=COLLECTION_NAME,
            scroll_filter=Filter(
                must=[FieldCondition(key="metadata.source", match=MatchValue(value=src))]
            ),
            limit=1,
            with_payload=["metadata.file_hash"],
            with_vectors=False,
        )
        file_hash = None
        if points:
            file_hash = (points[0].payload or {}).get("metadata", {}).get("file_hash")
        indexed[src] = file_hash

    return indexed


def sanitize_text(text: str) -> str:
    """Repair UTF-16 surrogate pairs and replace lone surrogates from PDF extraction."""
    try:
        text.encode("utf-8")
        return text
    except UnicodeEncodeError:
        repaired = text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
        return repaired.encode("utf-8", errors="replace").decode("utf-8")


def load_pdf_documents(file_path: str) -> list[Document]:
    reader = PdfReader(file_path)
    docs = []
    for page_num, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            docs.append(
                Document(
                    page_content=text,
                    metadata={"source": file_path, "page": page_num},
                )
            )
    return docs


def _load_epub_documents_from_zip(file_path: str) -> list[Document]:
    """Best-effort EPUB reader for archives with missing manifest entries."""
    with zipfile.ZipFile(file_path) as zf:
        names = set(zf.namelist())
        opf_path = None
        try:
            container = ET.fromstring(zf.read("META-INF/container.xml"))
            for elem in container.iter():
                if elem.tag.endswith("rootfile") and elem.get("full-path"):
                    opf_path = elem.get("full-path")
                    break
        except (KeyError, ET.ParseError):
            pass

        html_paths: list[str] = []
        if opf_path and opf_path in names:
            opf_dir = posixpath.dirname(opf_path)
            try:
                opf = ET.fromstring(zf.read(opf_path))
                manifest: dict[str, str] = {}
                for elem in opf.iter():
                    tag = elem.tag.rsplit("}", 1)[-1]
                    if tag == "item" and elem.get("id") and elem.get("href"):
                        href = unquote(elem.get("href").split("#", 1)[0])
                        manifest[elem.get("id")] = posixpath.normpath(
                            posixpath.join(opf_dir, href)
                        )
                for elem in opf.iter():
                    tag = elem.tag.rsplit("}", 1)[-1]
                    if tag == "itemref" and elem.get("idref") in manifest:
                        path = manifest[elem.get("idref")]
                        if path.lower().endswith((".html", ".xhtml", ".htm")) and path in names:
                            html_paths.append(path)
            except ET.ParseError:
                pass

        if not html_paths:
            html_paths = sorted(
                n for n in names
                if n.lower().endswith((".html", ".xhtml", ".htm"))
            )

        chapters = []
        for path in html_paths:
            soup = BeautifulSoup(zf.read(path), "html.parser")
            text = soup.get_text(separator="\n", strip=True)
            if text:
                chapters.append(text)

    full_text = "\n\n".join(chapters)
    if not full_text.strip():
        return []
    return [Document(page_content=full_text, metadata={"source": file_path})]


def load_epub_documents(file_path: str) -> list[Document]:
    try:
        book = epub.read_epub(file_path)
    except Exception as e:
        print(f"  [!] EPUB malformed ({e}); reading HTML entries directly from archive...")
        return _load_epub_documents_from_zip(file_path)

    chapters = []
    for item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT):
        soup = BeautifulSoup(item.get_content(), "html.parser")
        text = soup.get_text(separator="\n", strip=True)
        if text:
            chapters.append(text)
    full_text = "\n\n".join(chapters)
    if not full_text.strip():
        return []
    return [Document(page_content=full_text, metadata={"source": file_path})]


def extract_and_chunk_files(folder: Path, client: QdrantClient) -> list:
    files = sorted(
        f.resolve() for f in folder.rglob("*")
        if f.is_file() and f.suffix.lower() in {".pdf", ".epub"}
    )
    if not files:
        print("No .pdf or .epub files found in the current directory or its subdirectories.")
        return []

    indexed_files = get_indexed_files(client)
    docs = []
    skipped = 0
    processed = 0

    for file_path in files:
        source_str = str(file_path)
        rel_path = file_path.relative_to(folder.resolve())
        current_hash = compute_file_hash(file_path)

        if source_str in indexed_files:
            if indexed_files[source_str] == current_hash:
                skipped += 1
                continue
            else:
                print(f"Modified: {rel_path} (removing old vectors...)")
                client.delete(
                    collection_name=COLLECTION_NAME,
                    points_selector=Filter(
                        must=[FieldCondition(key="metadata.source", match=MatchValue(value=source_str))]
                    ),
                )

        print(f"Loading: {rel_path}...")
        try:
            loaded_docs = []
            if file_path.suffix.lower() == ".pdf":
                loaded_docs = load_pdf_documents(source_str)
            elif file_path.suffix.lower() == ".epub":
                loaded_docs = load_epub_documents(source_str)

            # Stamp normalized path & file hash onto every document before splitting
            for d in loaded_docs:
                d.page_content = sanitize_text(d.page_content)
                d.metadata["source"] = source_str
                d.metadata["file_hash"] = current_hash

            docs.extend(loaded_docs)
            processed += 1
        except Exception as e:
            print(f"  [!] Failed to load {rel_path}: {e}")

    print(f"Scan summary: {processed} new/updated file(s) to index, {skipped} unchanged file(s) skipped.")
    if not docs:
        return []

    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = splitter.split_documents(docs)
    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = idx
    print(f"Extracted {len(chunks)} chunks from {processed} file(s).")
    return chunks


def get_vector_store(
    client: QdrantClient,
    dense_embeddings: BGEM3DenseEmbeddings,
    sparse_embeddings: BGEM3SparseEmbeddings,
    recreate: bool = False,
) -> QdrantVectorStore:
    if recreate and client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)

    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config={"dense": VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE)},
            sparse_vectors_config={"sparse": SparseVectorParams(index=SparseIndexParams())},
        )

    # Idempotent: ensures Facet API & filtered deletes always have their keyword index
    client.create_payload_index(
        collection_name=COLLECTION_NAME,
        field_name="metadata.source",
        field_schema=PayloadSchemaType.KEYWORD,
    )

    return QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=dense_embeddings,
        sparse_embedding=sparse_embeddings,
        retrieval_mode=RetrievalMode.HYBRID,
        vector_name="dense",
        sparse_vector_name="sparse",
    )


def ingest_chunks(vector_store: QdrantVectorStore, chunks: list, batch_size: int = 64):
    total = len(chunks)
    for i in range(0, total, batch_size):
        batch = chunks[i : i + batch_size]
        vector_store.add_documents(batch)
        print(f"  Indexed {min(i + batch_size, total)}/{total} chunks...")


def format_docs(docs) -> str:
    formatted = []
    cwd = Path.cwd().resolve()
    for d in docs:
        raw_source = Path(d.metadata.get("source", "unknown"))
        try:
            source = str(raw_source.relative_to(cwd))
        except ValueError:
            source = raw_source.name
        page = d.metadata.get("page", "")
        page_str = f" (page {page + 1})" if isinstance(page, int) else ""
        formatted.append(f"[{source}{page_str}]\n{d.page_content}")
    return "\n\n---\n\n".join(formatted)


def chat_loop(vector_store: QdrantVectorStore, model_name: str):
    retriever = vector_store.as_retriever(search_kwargs={"k": DEFAULT_TOP_K})
    llm = ChatOpenRouter(model=model_name, temperature=0.2)

    prompt = ChatPromptTemplate.from_messages([
        ("system", RAG_SYSTEM_PROMPT        ),
        ("human", "{question}"),
    ])

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    print(f"\nReady! Hybrid BGE-M3 + '{model_name}' via OpenRouter. Type 'exit' or 'quit' to stop.\n")
    while True:
        try:
            query = input("Ask > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not query:
            continue
        if query.lower() in {"exit", "quit"}:
            break

        print("\nThinking...\n")
        for chunk in rag_chain.stream(query):
            print(chunk, end="", flush=True)
        print("\n" + "-" * 60 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Hybrid RAG CLI with BGE-M3, Qdrant Service & OpenRouter")
    parser.add_argument("--ingest", action="store_true", help="Scan current folder for .pdf/.epub files and index them")
    parser.add_argument("--ingest-dir", metavar="PATH", help="Folder to scan recursively for .pdf/.epub files (implies --ingest)")
    parser.add_argument("--recreate", action="store_true", help="Delete existing Qdrant collection before ingesting")
    parser.add_argument("--embed-url", default=os.getenv("BGE_M3_URL", DEFAULT_BGE_M3_URL), help="FastAPI BGE-M3 server URL")
    parser.add_argument("--model", default="openrouter/free", help="OpenRouter model slug")
    parser.add_argument("--qdrant-url", default=os.getenv("QDRANT_URL", DEFAULT_QDRANT_URL), help="Qdrant container URL")
    parser.add_argument("--qdrant-api-key", default=os.getenv("QDRANT_API_KEY"), help="Optional Qdrant API key")
    args = parser.parse_args()

    if not os.getenv("OPENROUTER_API_KEY"):
        raise OSError("Set OPENROUTER_API_KEY in your environment or .env file.")

    bge_api = FastAPIBGEM3Client(base_url=args.embed_url)
    bge_api.check_health()

    dense_embeddings = BGEM3DenseEmbeddings(bge_api)
    sparse_embeddings = BGEM3SparseEmbeddings(bge_api)

    client = get_qdrant_client(args.qdrant_url, args.qdrant_api_key)
    vector_store = get_vector_store(client, dense_embeddings, sparse_embeddings, recreate=args.recreate)

    ingest_dir = Path(args.ingest_dir).expanduser() if args.ingest_dir else Path.cwd()
    if args.ingest_dir and not ingest_dir.is_dir():
        parser.error(f"--ingest-dir is not a directory: {ingest_dir}")

    if args.ingest or args.recreate or args.ingest_dir:
        chunks = extract_and_chunk_files(ingest_dir.resolve(), client)
        if chunks:
            print("Generating dense + sparse BGE-M3 embeddings (1 call per batch) and storing in Qdrant...")
            try:
                ingest_chunks(vector_store, chunks)
            except Exception:
                sources = {
                    c.metadata.get("source")
                    for c in chunks
                    if c.metadata.get("source")
                }
                print(
                    f"[!] Ingestion failed; removing partially indexed vectors for "
                    f"{len(sources)} file(s) so a retry starts clean..."
                )
                try:
                    client.delete(
                        collection_name=COLLECTION_NAME,
                        points_selector=Filter(
                            must=[
                                FieldCondition(
                                    key="metadata.source",
                                    match=MatchAny(any=list(sources)),
                                )
                            ]
                        ),
                    )
                except Exception as cleanup_err:
                    print(
                        f"[!] Cleanup also failed ({cleanup_err}). "
                        "Re-run with --recreate before ingesting again."
                    )
                raise
            print("Ingestion complete!")

    chat_loop(vector_store, args.model)


if __name__ == "__main__":
    main()
