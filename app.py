"""Streamlit frontend for the Agri-Assistant."""

from __future__ import annotations

import asyncio
import io
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List

import streamlit as st

from rag.pipeline import get_rag_pipeline
from services.crop_disease import get_crop_disease_service
from services.market import get_market_service
from services.translation import get_translation_service
from services.weather import get_weather_service


LOGGER = logging.getLogger(__name__)


def ensure_logging() -> None:
	level = logging.DEBUG if st.query_params.get("debug") else logging.INFO
	logging.basicConfig(level=level, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")


def init_session_state() -> None:
	if "messages" not in st.session_state:
		st.session_state["messages"] = []
	if "scheme_messages" not in st.session_state:
		st.session_state["scheme_messages"] = []
	if "source_lang" not in st.session_state:
		st.session_state["source_lang"] = "en"
	if "vector_status" not in st.session_state:
		st.session_state["vector_status"] = detect_vector_store_state()


def detect_vector_store_state() -> str:
	directory = Path(os.getenv("VECTOR_STORE_DIRECTORY", "data/vector_store"))
	if not directory.exists():
		return "missing"
	latest_marker = directory / "latest"
	if latest_marker.exists():
		return f"ready ({latest_marker.read_text().strip()})"
	subdirs = [p.name for p in directory.glob("*") if p.is_dir()]
	if subdirs:
		return f"ready ({subdirs[-1]})"
	return "empty"


async def fetch_enrichment(location: str, crop: str) -> Dict[str, Any]:
	weather_service = get_weather_service()
	market_service = get_market_service()
	weather_task = asyncio.create_task(weather_service.get_weather(location)) if location else None
	market_task = asyncio.create_task(market_service.get_prices(crop, region=location)) if crop else None
	weather_report = await weather_task if weather_task else None
	market_report = await market_task if market_task else None
	return {"weather": weather_report, "market": market_report}


def render_header() -> None:
	st.title("Agri-Assistant")
	st.caption("Multilingual agronomy copilot with live weather and mandi insights")



def render_sidebar() -> Dict[str, Any]:
	st.sidebar.header("Context settings")
	location = st.sidebar.text_input("Location (city, district)", value="")
	crop = st.sidebar.text_input("Crop for market prices", value="")
	st.sidebar.divider()
	st.sidebar.write("Weather and market data cached ~15 min per location.")

	with st.sidebar.expander("Scheme Eligibility Settings"):
		age = st.number_input("Age (Years)", min_value=0, max_value=120, value=0, step=1)
		income = st.number_input("Annual Income (₹)", min_value=0, value=0, step=5000)
		land_size = st.number_input("Land Size (acres)", min_value=0.0, value=0.0, step=0.5)

	st.sidebar.divider()
	language_options = ["English", "Hindi", "Gujarati", "Marathi", "Tamil", "Telugu", "Bengali", "Kannada", "Malayalam", "Punjabi", "Odia"]
	language = st.sidebar.selectbox("Preferred Language", language_options, index=0)

	return {
		"location": location, 
		"crop": crop,
		"age": age if age > 0 else None,
		"income": income if income > 0 else None,
		"land_size": land_size if land_size > 0 else None,
		"language": language
	}


def display_messages() -> None:
	for message in st.session_state["messages"]:
		with st.chat_message(message["role"]):
			st.markdown(message["content"])


def handle_user_prompt(prompt: str, context: Dict[str, str]) -> None:
	translation_service = get_translation_service()
	rag = get_rag_pipeline()

	st.session_state["messages"].append({"role": "user", "content": prompt})
	with st.chat_message("assistant"):
		status = st.status("Processing", expanded=True)
		status.write("Detecting language and translating query …")
		to_en = translation_service.translate_to_english(prompt)
		st.session_state["source_lang"] = to_en.source_lang

		status.write("Fetching weather and market data …")
		enrichment = asyncio.run(fetch_enrichment(context["location"], context["crop"]))

		status.write("Retrieving knowledge base context …")
		rag_response = rag.query(
            to_en.text, 
            chat_history=_chat_history(), 
            location=context.get("location"), 
            crop=context.get("crop"),
            enrichment=enrichment,
            language=context.get("language")
        )

		answer_text = rag_response.answer
		# By passing the language directly to Gemini, we instruct it to respond natively. 
		# This bypasses the need for backend re-translation!

		status.update(label="Complete", state="complete")
		render_assistant_output(answer_text, rag_response, enrichment)

		st.session_state["messages"].append({"role": "assistant", "content": answer_text})


def _chat_history() -> List[str]:
	history = []
	for message in st.session_state["messages"][-6:]:  # last 6 turns for brevity
		prefix = "Farmer says:" if message["role"] == "user" else "Assistant:"
		history.append(f"{prefix} {message['content']}")
	return history


def render_assistant_output(answer_text, rag_response, enrichment) -> None:
	st.markdown(answer_text)
	if rag_response.sources:
		with st.expander("Sources"):
			for idx, source in enumerate(rag_response.sources, start=1):
				score_text = f"{source.score:.2f}" if source.score is not None else "n/a"
				st.markdown(f"**{idx}. {source.title or 'Untitled'}** — score: {score_text}")
				st.write(source.snippet)
	if rag_response.warnings:
		st.warning("\n".join(rag_response.warnings))

	weather_report = enrichment.get("weather")
	market_report = enrichment.get("market")

	cols = st.columns([2, 1], gap="medium")
	with cols[0]:
		if weather_report:
			st.subheader("Weather")
			if weather_report.current:
				current = weather_report.current
				st.metric("Temp (°C)", current.temperature_c)
				st.write(
					f"Humidity: {current.humidity_pct}%\n\nWind: {current.wind_speed_mps} m/s"
				)
				if current.precipitation_probability is not None:
					st.write(f"Rain probability: {current.precipitation_probability * 100:.0f}%")
				if weather_report.advice:
					st.info(weather_report.advice)
			else:
				st.write(weather_report.advice or "No weather data available.")
	with cols[1]:
		if market_report:
			st.subheader("Market prices")
			for quote in market_report.quotes:
				st.write(
					f"{quote.market}: ₹{quote.modal_price or '-'} / {quote.unit or 'quintal'}"
				)
			if market_report.advisory:
				st.info(market_report.advisory)


def render_disease_tab() -> None:
	"""Render the Crop Disease Detection tab UI."""
	st.header("🔬 Crop Disease Detection")
	st.write(
		"Upload a photo of your crop and Gemini AI will analyze it for diseases, "
		"pests, or nutritional deficiencies and provide treatment recommendations."
	)

	disease_service = get_crop_disease_service()
	if not disease_service.is_available():
		st.error(
			"Crop disease detection is currently unavailable. "
			"Please ensure **GEMINI_API_KEY** is set in your `.env` file."
		)
		return

	uploaded_file = st.file_uploader(
		"Upload a crop photo",
		type=["jpg", "jpeg", "png", "webp"],
		help="Take a clear, close-up photo of the affected leaves, stems, or fruit for best results.",
	)

	if uploaded_file is not None:
		# Read bytes once; reuse for both preview and API call
		image_bytes = uploaded_file.read()
		mime_type = uploaded_file.type or "image/jpeg"
		st.image(io.BytesIO(image_bytes), caption="Uploaded crop image", use_column_width="always")
		if st.button("🔍 Analyze for Disease", type="primary"):
			with st.spinner("Analyzing image with Gemini AI…"):
				result = disease_service.analyze_image(image_bytes, mime_type=mime_type)

			if result.success:
				st.success("✅ Analysis complete!")
				# Summary metrics row
				cols = st.columns(4)
				with cols[0]:
					st.metric("Crop", result.crop or "—")
				with cols[1]:
					st.metric("Condition", result.disease or "—")
				with cols[2]:
					severity_val = result.severity or "—"
					st.metric("Severity", severity_val)
				with cols[3]:
					st.metric("Confidence", result.confidence or "—")
				st.divider()
				st.markdown(result.diagnosis)
			else:
				st.error(f"❌ {result.error}")
	else:
		st.info(
			"💡 **Tips for best results:**\n"
			"- Take a clear, well-lit photo\n"
			"- Focus on the affected area (leaves, stem, fruit)\n"
			"- Include both healthy and diseased parts for comparison\n"
			"- Avoid blurry or dark images"
		)


def _scheme_chat_history() -> List[str]:
	history = []
	for message in st.session_state["scheme_messages"][-6:]:
		prefix = "Farmer says:" if message["role"] == "user" else "Assistant:"
		history.append(f"{prefix} {message['content']}")
	return history


def handle_scheme_prompt(prompt: str, context: Dict[str, Any]) -> None:
	translation_service = get_translation_service()
	rag = get_rag_pipeline()

	st.session_state["scheme_messages"].append({"role": "user", "content": prompt})
	with st.chat_message("assistant"):
		status = st.status("Processing", expanded=True)
		status.write("Detecting language and translating query …")
		to_en = translation_service.translate_to_english(prompt)
		source_lang = to_en.source_lang

		status.write("Analyzing eligibility and searching knowledge base …")
		rag_response = rag.query(
			to_en.text, 
			chat_history=_scheme_chat_history(), 
			location=context.get("location"),
			crop=context.get("crop"),
			age=str(context.get("age")) if context.get("age") else None,
			income=str(context.get("income")) if context.get("income") else None,
			land_size=str(context.get("land_size")) if context.get("land_size") else None,
			is_scheme=True
		)

		answer_text = rag_response.answer
		if source_lang != "en":
			status.write("Translating response back to user language …")
			translated = translation_service.translate_from_english(answer_text, source_lang)
			answer_text = translated.text

		status.update(label="Complete", state="complete")
		
		st.markdown(answer_text)
		if rag_response.sources:
			with st.expander("Sources"):
				for idx, source in enumerate(rag_response.sources, start=1):
					score_text = f"{source.score:.2f}" if source.score is not None else "n/a"
					st.markdown(f"**{idx}. {source.title or 'Untitled'}** — score: {score_text}")
					st.write(source.snippet)
		if rag_response.warnings:
			st.warning("\\n".join(rag_response.warnings))

		st.session_state["scheme_messages"].append({"role": "assistant", "content": answer_text})


def render_schemes_tab(context: Dict[str, Any]) -> None:
	st.header("📜 Government Schemes Eligibility & Info")
	st.write("Explore agricultural schemes, subsidies, and verify your eligibility using the sidebar settings.")

	for message in st.session_state["scheme_messages"]:
		with st.chat_message(message["role"]):
			st.markdown(message["content"])

	if prompt := st.chat_input("E.g., What schemes am I eligible for?", key="scheme_input"):
		handle_scheme_prompt(prompt, context)


def main() -> None:
	st.set_page_config(page_title="Agri-Assistant", layout="wide")
	ensure_logging()
	init_session_state()

	render_header()
	context = render_sidebar()

	tab_chat, tab_disease, tab_schemes = st.tabs(["💬 Agronomy Assistant", "🔬 Crop Disease Detection", "📜 Government Schemes"])

	with tab_chat:
		display_messages()
		if prompt := st.chat_input("Ask about crop management, pest control, irrigation…"):
			handle_user_prompt(prompt, context)

	with tab_disease:
		render_disease_tab()
        
	with tab_schemes:
		render_schemes_tab(context)


if __name__ == "__main__":
	main()

