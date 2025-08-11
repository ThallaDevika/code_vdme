import os
import io
from typing import List, Optional

import streamlit as st
from dotenv import load_dotenv

# Optional dependencies
try:
    import tiktoken  # type: ignore
except Exception:
    tiktoken = None  # Fallback when not installed

try:
    from pypdf import PdfReader  # type: ignore
except Exception:
    PdfReader = None

try:
    import docx  # type: ignore
except Exception:
    docx = None

try:
    from openai import OpenAI
    from openai.types.chat import ChatCompletion
except Exception as exc:  # pragma: no cover
    raise RuntimeError("openai package is required. Install with `pip install openai`." ) from exc


# -----------------------------
# Environment & Page Config
# -----------------------------
load_dotenv()
st.set_page_config(page_title="AI App", page_icon="🤖", layout="wide")


# -----------------------------
# Utility: Tokenization helpers
# -----------------------------
def estimate_token_count(text: str) -> int:
    if not text:
        return 0
    if tiktoken is None:
        # Heuristic: ~4 chars/token
        return max(1, len(text) // 4)
    # Use cl100k_base, compatible with most modern OpenAI models
    enc = tiktoken.get_encoding("cl100k_base")
    return len(enc.encode(text))


def split_text_into_token_chunks(text: str, max_tokens: int = 1200, overlap_tokens: int = 100) -> List[str]:
    if not text:
        return []
    if tiktoken is None:
        # Fallback: split by characters roughly approximating tokens
        approx_chars = max_tokens * 4
        overlap_chars = overlap_tokens * 4
        chunks = []
        start = 0
        while start < len(text):
            end = min(len(text), start + approx_chars)
            chunks.append(text[start:end])
            start = end - overlap_chars
            if start < 0:
                start = 0
        return chunks

    enc = tiktoken.get_encoding("cl100k_base")
    token_ids = enc.encode(text)
    chunks: List[str] = []
    start = 0
    while start < len(token_ids):
        end = min(len(token_ids), start + max_tokens)
        chunk_ids = token_ids[start:end]
        chunks.append(enc.decode(chunk_ids))
        start = end - overlap_tokens
        if start < 0:
            start = 0
    return chunks


# -----------------------------
# Provider and Client helpers
# -----------------------------
def get_default_base_url(provider_name: str) -> Optional[str]:
    name = provider_name.lower().strip()
    if name == "openrouter":
        return "https://openrouter.ai/api/v1"
    if name == "groq":
        return "https://api.groq.com/openai/v1"
    if name == "ollama":
        return "http://localhost:11434/v1"
    # openai or unknown -> use SDK default
    return None


def get_default_model(provider_name: str) -> str:
    name = provider_name.lower().strip()
    if name == "openrouter":
        return "openrouter/auto"
    if name == "groq":
        return "llama-3.1-8b-instant"
    if name == "ollama":
        return "llama3.1"
    return "gpt-4o-mini"


def build_openai_client(api_key: Optional[str], base_url: Optional[str]) -> OpenAI:
    # The OpenAI client accepts None for base_url to use default
    client = OpenAI(api_key=api_key, base_url=base_url)
    return client


# -----------------------------
# Sidebar: Provider configuration
# -----------------------------
def sidebar_configuration() -> dict:
    st.sidebar.header("Provider")

    # Load defaults from environment
    env_provider = os.environ.get("PROVIDER", "openai")
    env_base_url = os.environ.get("OPENAI_BASE_URL")
    env_api_key = os.environ.get("OPENAI_API_KEY")
    env_model = os.environ.get("OPENAI_MODEL")

    provider = st.sidebar.selectbox(
        "Provider",
        options=["openai", "openrouter", "groq", "ollama"],
        index=["openai", "openrouter", "groq", "ollama"].index(env_provider)
        if env_provider in ["openai", "openrouter", "groq", "ollama"] else 0,
    )

    default_base_url = get_default_base_url(provider)
    base_url = st.sidebar.text_input(
        "Base URL (OpenAI-compatible)",
        value=env_base_url if env_base_url else (default_base_url or ""),
        help="Leave blank for OpenAI. For OpenRouter/Groq/Ollama use their OpenAI-compatible endpoints.",
    )

    # Key field (hide for Ollama typically)
    api_key_label = "API Key (OpenAI/OpenRouter/Groq)"
    api_key_help = "Not required for local Ollama"
    api_key = st.sidebar.text_input(
        api_key_label,
        type="password",
        value=env_api_key or "",
        help=api_key_help,
        placeholder="sk-...",
    )

    model = st.sidebar.text_input(
        "Model",
        value=env_model or get_default_model(provider),
        help="Override the model name to use per provider",
    )

    st.sidebar.divider()
    st.sidebar.caption("This app uses the OpenAI-compatible API across providers.")

    return {
        "provider": provider,
        "base_url": base_url.strip() or None,
        "api_key": api_key.strip() or None,
        "model": model.strip(),
    }


# -----------------------------
# Chat Assistant
# -----------------------------
def ensure_chat_state() -> None:
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = [
            {"role": "system", "content": "You are a helpful AI assistant."}
        ]


def render_chat_tab(client: OpenAI, model_name: str) -> None:
    ensure_chat_state()

    st.subheader("Chat")

    # Display prior messages (excluding system)
    for message in st.session_state.chat_messages:
        if message["role"] == "system":
            continue
        with st.chat_message(message["role"]):
            st.write(message["content"]) 

    user_prompt = st.chat_input("Ask anything…")
    if user_prompt:
        # Append user message
        st.session_state.chat_messages.append({"role": "user", "content": user_prompt})
        with st.chat_message("user"):
            st.write(user_prompt)

        # Assistant placeholder for streaming
        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            full_response = ""

            # Try streaming first, fall back to non-streaming
            try:
                stream = client.chat.completions.create(
                    model=model_name,
                    messages=st.session_state.chat_messages,
                    stream=True,
                    temperature=0.7,
                )
                for event in stream:
                    delta = getattr(event.choices[0].delta, "content", None)
                    if delta:
                        full_response += delta
                        message_placeholder.markdown(full_response)
            except Exception:
                try:
                    completion: ChatCompletion = client.chat.completions.create(
                        model=model_name,
                        messages=st.session_state.chat_messages,
                        temperature=0.7,
                    )
                    full_response = completion.choices[0].message.content or ""
                    message_placeholder.markdown(full_response)
                except Exception as exc:
                    full_response = f"Error: {exc}"
                    message_placeholder.error(full_response)

            # Save assistant message
            st.session_state.chat_messages.append({"role": "assistant", "content": full_response})

    # Utilities: clear history
    col1, col2 = st.columns([1, 3])
    with col1:
        if st.button("Clear chat"):
            st.session_state.chat_messages = [
                {"role": "system", "content": "You are a helpful AI assistant."}
            ]
            st.experimental_rerun()


# -----------------------------
# Summarizer
# -----------------------------
def extract_text_from_file(uploaded_file) -> str:
    if uploaded_file is None:
        return ""

    file_type = uploaded_file.type or ""
    file_name = uploaded_file.name.lower()

    # TXT
    if file_type.startswith("text/") or file_name.endswith(".txt"):
        bytes_data = uploaded_file.read()
        try:
            return bytes_data.decode("utf-8", errors="ignore")
        except Exception:
            return bytes_data.decode("latin-1", errors="ignore")

    # PDF
    if (file_type == "application/pdf" or file_name.endswith(".pdf")) and PdfReader is not None:
        reader = PdfReader(uploaded_file)
        pages_text: List[str] = []
        for page in reader.pages:
            try:
                pages_text.append(page.extract_text() or "")
            except Exception:
                pages_text.append("")
        return "\n".join(pages_text)

    # DOCX
    if (file_name.endswith(".docx") or file_type in {"application/vnd.openxmlformats-officedocument.wordprocessingml.document"}) and docx is not None:
        doc = docx.Document(uploaded_file)
        return "\n".join([para.text for para in doc.paragraphs])

    return ""


def summarize_large_text(client: OpenAI, model_name: str, text: str) -> str:
    if not text.strip():
        return "No text found in the uploaded file."

    chunks = split_text_into_token_chunks(text, max_tokens=1200, overlap_tokens=100)
    if not chunks:
        return "No content to summarize."

    # Map step: summarize each chunk
    partial_summaries: List[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        prompt_messages = [
            {"role": "system", "content": "You are a world-class text summarizer."},
            {
                "role": "user",
                "content": (
                    "Summarize the following part of a document clearly and concisely.\n"
                    "Focus on key points, data, and conclusions.\n\n"
                    f"Part {idx} of {len(chunks)}:\n\n{chunk}"
                ),
            },
        ]
        try:
            completion = client.chat.completions.create(
                model=model_name,
                messages=prompt_messages,
                temperature=0.3,
            )
            partial = completion.choices[0].message.content or ""
        except Exception as exc:
            partial = f"[Error summarizing part {idx}: {exc}]"
        partial_summaries.append(partial)

    # Reduce step: combine partial summaries
    combined_text = "\n\n".join(partial_summaries)
    final_messages = [
        {"role": "system", "content": "You are a world-class text summarizer."},
        {
            "role": "user",
            "content": (
                "You are given a set of partial summaries across a long document.\n"
                "Unify them into a single, non-redundant executive summary with headings and bullet points where helpful.\n"
                "Ensure factual consistency and avoid repetition.\n\n"
                f"Partial summaries:\n\n{combined_text}"
            ),
        },
    ]
    try:
        final_completion = client.chat.completions.create(
            model=model_name,
            messages=final_messages,
            temperature=0.2,
        )
        final_summary = final_completion.choices[0].message.content or ""
    except Exception as exc:
        final_summary = f"[Error combining summaries: {exc}]\n\n{combined_text}"

    return final_summary


def render_summarize_tab(client: OpenAI, model_name: str) -> None:
    st.subheader("Summarize a document")
    uploaded_file = st.file_uploader("Upload a PDF, DOCX, or TXT file", type=["pdf", "docx", "txt"])

    if uploaded_file is not None:
        with st.spinner("Extracting text…"):
            text = extract_text_from_file(uploaded_file)
            char_count = len(text)
            token_estimate = estimate_token_count(text)

        st.caption(f"Characters: {char_count:,} | Approx tokens: {token_estimate:,}")

        if char_count == 0:
            st.warning("No text detected. If the PDF is scanned, please OCR it first.")
            return

        if st.button("Summarize"):
            with st.spinner("Summarizing…"):
                summary = summarize_large_text(client, model_name, text)
            st.markdown("### Summary")
            st.write(summary)


# -----------------------------
# Main
# -----------------------------
def main() -> None:
    cfg = sidebar_configuration()
    client = build_openai_client(api_key=cfg["api_key"], base_url=cfg["base_url"]) 

    tabs = st.tabs(["Chat", "Summarize"])

    with tabs[0]:
        render_chat_tab(client, cfg["model"]) 

    with tabs[1]:
        render_summarize_tab(client, cfg["model"]) 


if __name__ == "__main__":
    main()