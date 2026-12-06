import os
from typing import Any

import streamlit as st
from chromadb.errors import ChromaError
from google.genai.errors import APIError

from rag import DEFAULT_GEMINI_MODEL, build_rag_graph


@st.cache_resource
def get_rag_graph(api_key: str, model_name: str) -> Any:
    return build_rag_graph(api_key, model_name)


st.set_page_config(
    page_title="Local RAG Research Assistant",
    page_icon="📚",
    layout="wide",
)
st.title("Local RAG Research Assistant")
st.caption(
    "Ask questions about your indexed research papers. "
    "Answers are grounded in retrieved passages and include citations."
)

with st.sidebar:
    st.header("Configuration")
    api_key = st.text_input(
        "Google Gemini API key",
        value=os.environ.get("GOOGLE_API_KEY", ""),
        type="password",
        help="Set GOOGLE_API_KEY in your environment or enter it for this session.",
    )
    model_name = st.text_input(
        "Gemini model",
        value=os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
    )
    st.caption("Semantic retrieval uses the local Sentence-Transformer index.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Retrieved paper passages"):
                for source in message["sources"]:
                    st.markdown(
                        f"**[{source['citation']}] "
                        f"{source['source']} — page {source['page']}**"
                    )
                    st.caption(source["text"])

question = st.chat_input("Ask a question about your papers")
if question:
    history = [
        {"role": message["role"], "content": message["content"]}
        for message in st.session_state.messages
    ]
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if not api_key.strip():
            st.error(
                "Enter a Google Gemini API key in the sidebar or set "
                "the GOOGLE_API_KEY environment variable."
            )
        else:
            try:
                with st.spinner("Searching papers and generating an answer..."):
                    graph = get_rag_graph(api_key, model_name)
                    result = graph.invoke(
                        {
                            "question": question,
                            "history": history,
                            "search_query": "",
                            "context": "",
                            "sources": [],
                            "answer": "",
                        }
                    )
                st.markdown(result["answer"])
                with st.expander("Retrieved paper passages"):
                    if not result["sources"]:
                        st.info("No matching paper passages were retrieved.")
                    for source in result["sources"]:
                        st.markdown(
                            f"**[{source['citation']}] "
                            f"{source['source']} — page {source['page']}**"
                        )
                        st.caption(source["text"])
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": result["answer"],
                        "sources": result["sources"],
                    }
                )
            except (APIError, ChromaError, RuntimeError, ValueError) as error:
                st.error(f"Could not answer the question: {error}")
