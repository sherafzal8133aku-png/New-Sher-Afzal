"""Chat with your PDF - a beginner-friendly Streamlit app using the Groq API."""

import re
import streamlit as st
from groq import Groq
from pypdf import PdfReader

st.set_page_config(page_title="Chat with your PDF", page_icon="📄")
st.title("📄 Chat with your PDF")

# ---------------------------------------------------------------
# 1. Read the API key from Streamlit secrets (never hard-code it!)
# ---------------------------------------------------------------
try:
    api_key = st.secrets["GROQ_API_KEY"]
except Exception:
    api_key = None

if not api_key:
    st.warning(
        "🔑 The Groq API key is missing. Add `GROQ_API_KEY` in "
        "Streamlit secrets (see the README), then reload this page."
    )
    st.stop()  # Stop here so the rest of the app does not run

client = Groq(api_key=api_key)


# ---------------------------------------------------------------
# 2. Helper functions
# ---------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)  # re-fetch at most once an hour
def get_chat_models(key: str) -> list[str]:
    """Ask Groq which models exist, and keep only the text chat models."""
    models = Groq(api_key=key).models.list().data
    skip = ("whisper", "guard", "tts", "playai", "orpheus", "compound", "embed")
    names = [
        m.id for m in models
        if getattr(m, "active", True) and not any(s in m.id.lower() for s in skip)
    ]
    return sorted(names)


@st.cache_data(show_spinner=False)
def read_pdf(file_bytes: bytes) -> list[str]:
    """Return a list with the text of each page (index 0 = page 1)."""
    import io
    reader = PdfReader(io.BytesIO(file_bytes))
    return [(page.extract_text() or "").strip() for page in reader.pages]


def find_relevant_pages(pages: list[str], question: str, top_n: int = 5):
    """Pick the pages that share the most words with the question.
    Free Groq models have small limits, so we send only a few pages."""
    words = set(re.findall(r"\w{3,}", question.lower()))
    scored = []
    for number, text in enumerate(pages, start=1):
        text_words = re.findall(r"\w{3,}", text.lower())
        score = sum(1 for w in text_words if w in words)
        scored.append((score, number))
    scored.sort(reverse=True)  # highest score first
    best = [number for score, number in scored[:top_n] if score > 0]
    return sorted(best) or list(range(1, min(top_n, len(pages)) + 1))


# ---------------------------------------------------------------
# 3. Sidebar: upload a PDF and choose a model
# ---------------------------------------------------------------
uploaded = st.file_uploader("Upload a PDF", type="pdf")

try:
    model_list = get_chat_models(api_key)
except Exception as e:
    st.error(f"Could not load the model list from Groq: {e}")
    st.stop()

model = st.selectbox("Choose a model (fetched live from Groq)", model_list)

if not uploaded:
    st.info("👆 Upload a PDF to get started.")
    st.stop()

pages = read_pdf(uploaded.getvalue())
if not any(pages):
    st.error(
        "😕 This PDF has no readable text. It may be a scanned image. "
        "Please try a PDF with selectable text."
    )
    st.stop()

st.success(f"Loaded **{uploaded.name}** ({len(pages)} pages).")

# ---------------------------------------------------------------
# 4. Chat history (reset when a new file is uploaded)
# ---------------------------------------------------------------
if st.session_state.get("file_name") != uploaded.name:
    st.session_state.file_name = uploaded.name
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ---------------------------------------------------------------
# 5. Handle a new question
# ---------------------------------------------------------------
question = st.chat_input("Ask a question about your PDF...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # Build the context from the most relevant pages, labelled by page number
    chosen = find_relevant_pages(pages, question)
    context = "\n\n".join(f"[Page {n}]\n{pages[n - 1][:3000]}" for n in chosen)

    system_prompt = (
        "You answer questions using ONLY the PDF excerpts below. "
        "Always mention the page number(s) you used, like (Page 3). "
        "If the answer is not in the excerpts, reply exactly: "
        "\"I couldn't find that in the PDF.\" Never guess or use outside knowledge.\n\n"
        f"PDF EXCERPTS:\n{context}"
    )

    # Send the system prompt plus the last few chat turns for follow-ups
    messages = [{"role": "system", "content": system_prompt}]
    messages += st.session_state.messages[-6:]

    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                response = client.chat.completions.create(
                    model=model, messages=messages, temperature=0
                )
            answer = response.choices[0].message.content
        except Exception as e:
            answer = f"⚠️ Something went wrong talking to Groq: {e}"
        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
