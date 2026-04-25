"""CLI utility for building the vector store from PDFs."""

from __future__ import annotations

import json
import logging
import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import Iterable, List, Tuple

import fitz  # PyMuPDF
import typer
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel
from rich.console import Console
from rich.progress import track


LOGGER = logging.getLogger(__name__)
console = Console()
app = typer.Typer(add_completion=False, help="Build or refresh the knowledge base vector store.")


class DocumentChunk(BaseModel):
    text: str
    metadata: dict


def configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    )


def load_pdf_documents(pdf_dir: Path) -> List[DocumentChunk]:
    chunks: List[DocumentChunk] = []
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=200)
    pdf_files = sorted(pdf_dir.glob("*.pdf"))
    if not pdf_files:
        console.print(f"[yellow]No PDFs found in {pdf_dir}. Nothing to ingest.[/yellow]")
        return chunks
    for pdf_path in track(pdf_files, description="Reading PDFs"):
        loader = PyMuPDFLoader(str(pdf_path))
        documents = loader.load()
        split_docs = splitter.split_documents(documents)
        manifest_meta = lookup_manifest_metadata(pdf_path)
        for doc in split_docs:
            metadata = {**doc.metadata, **manifest_meta}
            chunks.append(DocumentChunk(text=doc.page_content, metadata=metadata))
    return chunks


def lookup_manifest_metadata(pdf_path: Path) -> dict:
    manifest_path = pdf_path.parent.parent / "manifest.sample.json"
    if not manifest_path.exists():
        return {"source": pdf_path.name}
    try:
        manifest = json.loads(manifest_path.read_text())
    except json.JSONDecodeError:
        LOGGER.warning("Manifest at %s is invalid JSON", manifest_path)
        return {"source": pdf_path.name}
    for entry in manifest:
        if entry.get("filename") == pdf_path.name:
            return {**entry, "source": pdf_path.name}
    return {"source": pdf_path.name}


def build_vector_store(chunks: Iterable[DocumentChunk], output_dir: Path, refresh: bool, model_name: str) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    version_tag = datetime.utcnow().strftime("%Y%m%d-%H%M%S")
    version_dir = output_dir / version_tag
    if refresh:
        for child in output_dir.iterdir():
            if child.is_dir():
                console.print(f"[cyan]Removing stale vector store {child}[/cyan]")
                shutil.rmtree(child, ignore_errors=True)
    embeddings = HuggingFaceEmbeddings(model_name=model_name)
    documents = [chunk.text for chunk in chunks]
    metadatas = [chunk.metadata for chunk in chunks]
    if not documents:
        console.print("[yellow]No document chunks to embed. Skipping store creation.[/yellow]")
        return version_dir
    console.print("[green]Generating embeddings…[/green]")
    store = FAISS.from_texts(documents, embeddings, metadatas=metadatas)
    store.save_local(str(version_dir))
    (output_dir / "latest").write_text(version_tag)
    console.print(f"[green]Vector store saved to {version_dir}[/green]")
    return version_dir


@app.command()
def main(
    pdf_dir: Path = typer.Option(
        Path(os.getenv("PDF_SOURCE_DIRECTORY", "data/raw_pdfs")),
        exists=True,
        file_okay=False,
        help="Directory containing source PDFs.",
    ),
    store: Path = typer.Option(
        Path(os.getenv("VECTOR_STORE_DIRECTORY", "data/vector_store")),
        file_okay=False,
        help="Directory where the vector store should be stored.",
    ),
    refresh: bool = typer.Option(False, help="If set, delete previous vector stores before writing."),
    model_name: str = typer.Option(
        "sentence-transformers/all-MiniLM-L6-v2", help="Embedding model to use."
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable debug logging."),
) -> None:
    """Build the FAISS vector store from PDFs in ``pdf_dir``."""

    configure_logging(verbose)
    console.print(f"[bold]Scanning PDFs in {pdf_dir}[/bold]")
    chunks = load_pdf_documents(pdf_dir)
    if not chunks:
        console.print("[yellow]No data ingested. Exiting without creating a vector store.[/yellow]")
        raise typer.Exit(code=0)
    build_vector_store(chunks, store, refresh, model_name)


if __name__ == "__main__":  # pragma: no cover
    app()
