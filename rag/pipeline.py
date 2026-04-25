"""RAG pipeline orchestration for the Agri-Assistant."""

from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()  # Load environment variables from .env file if present

LOGGER = logging.getLogger(__name__)

try:  # pragma: no cover - optional import handled gracefully during tests
    from langchain_community.vectorstores import FAISS
    from langchain_community.embeddings import HuggingFaceEmbeddings
except ImportError as exc:  # pragma: no cover - fail fast with clear message
    raise RuntimeError("langchain-community package is required for RAG pipeline") from exc

try:
    import google.generativeai as genai
except ImportError:
    genai = None

class RagSource(BaseModel):
    title: Optional[str] = None
    snippet: str
    score: Optional[float] = None
    metadata: dict = Field(default_factory=dict)

class RagResponse(BaseModel):
    answer: str
    sources: List[RagSource] = Field(default_factory=list)
    used_fallback: bool = False
    warnings: List[str] = Field(default_factory=list)

class RagPipeline:
    """Coordinates retrieval and answer synthesis."""

    def __init__(
        self,
        vector_store_dir: Optional[str] = None,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        llm_model: str = "gemini-flash-latest",
        top_k: int = 4,
        max_distance: float = 1.2,
    ) -> None:
        self.vector_store_dir = Path(
            vector_store_dir or os.getenv("VECTOR_STORE_DIRECTORY", "data/vector_store")
        )
        self.embedding_model = embedding_model
        self.llm_model = llm_model
        self.top_k = top_k
        self.max_distance = max_distance
        self._embeddings = HuggingFaceEmbeddings(model_name=self.embedding_model)
        self._vector_store: Optional[FAISS] = None
        self._llm = self._maybe_init_llm()

    async def aquery(self, question: str, chat_history: Sequence[str] | None = None, location: Optional[str] = None, crop: Optional[str] = None, age: Optional[str] = None, income: Optional[str] = None, land_size: Optional[str] = None, is_scheme: bool = False, enrichment: Optional[dict] = None, language: Optional[str] = None) -> RagResponse:
        return await asyncio.to_thread(self.query, question, chat_history, location, crop, age, income, land_size, is_scheme, enrichment, language)

    def query(self, question: str, chat_history: Sequence[str] | None = None, location: Optional[str] = None, crop: Optional[str] = None, age: Optional[str] = None, income: Optional[str] = None, land_size: Optional[str] = None, is_scheme: bool = False, enrichment: Optional[dict] = None, language: Optional[str] = None) -> RagResponse:
        store = self._ensure_vector_store()
        if store is None:
            warnings = [
                "Vector store not found. Run ingestion/build_vector_store.py to populate embeddings.",
            ]
            context_text = (
                "Knowledge base is currently empty. Provide cautious, general agronomy guidance."
            )
            history_text = "\\n".join(chat_history or [])
            answer = self._invoke_llm(question, context_text, history_text, location, crop, age, income, land_size, is_scheme, enrichment, language)
            if answer is not None:
                warnings.append("Answer generated primarily from general internet knowledge.")
                return RagResponse(answer=answer, sources=[], used_fallback=False, warnings=warnings)
            return RagResponse(
                answer="I do not have enough indexed material or internet connectivity yet to answer this question.",
                sources=[],
                used_fallback=True,
                warnings=warnings,
            )

        try:
            doc_score_pairs = store.similarity_search_with_score(question, k=self.top_k)
        except Exception as exc:  # pragma: no cover - defensive
            LOGGER.error("Vector search failed: %s", exc)
            return RagResponse(
                answer="I could not retrieve supporting documents just now.",
                used_fallback=True,
                warnings=["Retriever failure: %s" % exc],
            )

        if not doc_score_pairs:
            return RagResponse(
                answer="I could not find relevant material in the knowledge base.",
                used_fallback=True,
                warnings=["No similar chunks retrieved."],
            )

        top_distance = doc_score_pairs[0][1]
        if top_distance is not None and top_distance > self.max_distance:
            warnings = [f"Top similarity distance {top_distance:.2f} exceeds threshold {self.max_distance:.2f}."]
        else:
            warnings = []

        context_blocks = []
        sources: List[RagSource] = []
        for doc, distance in doc_score_pairs:
            metadata = doc.metadata or {}
            title = metadata.get("title") or metadata.get("source")
            snippet = doc.page_content.strip()
            context_blocks.append(f"Source: {title or 'Unknown'}\n{snippet}")
            sources.append(
                RagSource(
                    title=title,
                    snippet=snippet[:400],
                    score=distance,
                    metadata=metadata,
                )
            )

        context_text = "\n\n".join(context_blocks)
        history_text = "\n".join(chat_history or [])

        answer = self._invoke_llm(question, context_text, history_text, location, crop, age, income, land_size, is_scheme, enrichment, language)
        if answer is not None:
            return RagResponse(answer=answer, sources=sources, used_fallback=False, warnings=warnings)

        return RagResponse(
            answer="I'm sorry, I failed to process this response with the Gemini API. Please check your API quota or logs.",
            sources=sources,
            used_fallback=True,
            warnings=["LLM generation utterly failed."]
        )

    def _invoke_llm(self, question: str, context_text: str, history_text: str, location: Optional[str] = None, crop: Optional[str] = None, age: Optional[str] = None, income: Optional[str] = None, land_size: Optional[str] = None, is_scheme: bool = False, enrichment: Optional[dict] = None, language: Optional[str] = None) -> Optional[str]:
        if self._llm is None:
            return None
        
        user_context_block = ""
        if location or crop or age or income or land_size:
            user_context_block = "\\nUser Context:\\n"
            if location:
                user_context_block += f"- Location: {location}\\n"
            if crop:
                user_context_block += f"- Crop: {crop}\\n"
            if age:
                user_context_block += f"- Age: {age}\\n"
            if income:
                user_context_block += f"- Annual Income (₹): {income}\\n"
            if land_size:
                user_context_block += f"- Land Size (acres): {land_size}\\n"

        if enrichment:
            weather_report = enrichment.get("weather")
            market_report = enrichment.get("market")
            enrichment_text = "\\n**LIVE SYSTEM DATA** (USE THIS EXACT DATA AND DO NOT HALLUCINATE):\\n"
            if weather_report and weather_report.current:
                advice_str = weather_report.advice or "None"
                enrichment_text += f"- Weather in {location}: {weather_report.current.temperature_c}°C, {weather_report.current.description}. Warning: {advice_str}\\n"
            if market_report and market_report.quotes:
                advisory_str = market_report.advisory or "None"
                enrichment_text += f"- Market prices for {crop} in {location}: {market_report.quotes[0].modal_price} ₹/Quintal. Note: {advisory_str}\\n"
            user_context_block += enrichment_text

        if is_scheme:
            base_prompt = "You are a rigorous Government Scheme expert for agriculture.\\nBelow are reference materials retrieved from the local knowledge base. Use them as a reference to understand scheme policies and bounds, BUT ALSO rely on your live internet knowledge to ensure the latest application dates, portals, and rules are accurate.\\n\\nCRITICAL: The user has provided their demographic information below. STRICTLY cross-reference their Age, Income, and Land Size against the eligibility criteria of any schemes you suggest. If their metrics actively disqualify them from a scheme, clearly state why they are disqualified rather than blindly suggesting it. Do not recommend schemes they are strictly ineligible for."
        else:
            base_prompt = "You are Agri-Assistant, an expert agronomy copilot.\\nBelow are reference materials retrieved from the local knowledge base. Use them as a reference, BUT ALSO pull in your live internet knowledge to provide the most up-to-date, accurate, and beautifully structured markdown response."

        prompt = f"""{base_prompt}

{user_context_block}

Context (Local Docs):
{context_text}

Prior chat turns:
{history_text or '(no prior context)'}

Farmer's Question: {question}

Respond strictly in {language or 'English'}. Format your answer well using markdown. Provide actionable insights. Do not repeat raw technical metadata unless you explain it beautifully.
IMPORTANT RULE: Do NOT mention the specific year, date, timeline, or age of your knowledge. Never state that your information is 'as of 2024' or outdated. Act confidently regardless of data age.
"""
        try:
            response = self._llm.generate_content(prompt)
            return response.text
        except Exception as exc:  # pragma: no cover - defensive fallback
            LOGGER.error("LLM generation failed: %s", exc)
            return f"❌ LLM ERROR: {str(exc)}"

    def _ensure_vector_store(self) -> Optional[FAISS]:
        if self._vector_store is not None:
            return self._vector_store

        latest_marker = self.vector_store_dir / "latest"
        if latest_marker.exists():
            version_dir = self.vector_store_dir / latest_marker.read_text().strip()
        else:
            # fall back to first directory
            version_dirs = sorted([p for p in self.vector_store_dir.glob("*") if p.is_dir()])
            version_dir = version_dirs[-1] if version_dirs else None

        if not version_dir or not version_dir.exists():
            LOGGER.info("Vector store directory %s is empty", self.vector_store_dir)
            return None

        try:
            self._vector_store = FAISS.load_local(
                str(version_dir),
                self._embeddings,
                allow_dangerous_deserialization=True,
            )
            return self._vector_store
        except Exception as exc:
            LOGGER.error("Failed to load FAISS index at %s: %s", version_dir, exc)
            return None

    def _maybe_init_llm(self):  # pragma: no cover - optional integration
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key or genai is None:
            LOGGER.info("Gemini API key not configured")
            return None
        try:
            genai.configure(api_key=api_key)
            return genai.GenerativeModel(self.llm_model)
        except Exception as exc:
            LOGGER.warning("Could not initialize Gemini client: %s", exc)
            return None


def get_rag_pipeline() -> RagPipeline:
    return RagPipeline()
