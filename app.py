"""Part E4: the care console (Streamlit). Run from the repository root:  streamlit run app.py

It needs no key and no network. The question goes through the guard first; an allowed question is answered by the
retrieval configuration selected in outputs/rag_choice.json (written by rag.py). Every question and its outcome is kept in
st.session_state.history and listed in the sidebar.
"""
import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import answer_question, build_store, load_choice

CHOICE = load_choice()                                   # strategy, k and threshold chosen in Part E2


@st.cache_resource
def get_store(strategy):
    """The chunk store (chunks and their embeddings) is built once and reused for every question."""
    return build_store(strategy)


st.title("Airtel care desk assistant")

if "history" not in st.session_state:
    st.session_state.history = []

question = st.text_input("Ask the care desk", key="question")
asked = st.button("Ask", key="ask")

if asked:
    decision = guard(question)
    if decision != "allow":
        st.warning("Blocked: " + decision)
        outcome = "blocked (" + decision + ")"
    else:
        answer = answer_question(get_store(CHOICE["strategy"]), question, CHOICE["k"], CHOICE["threshold"])
        if answer in (FALLBACK, REFUSAL):
            st.error(answer)
            outcome = "no answer"
        else:
            st.success(answer)
            outcome = "answered"
    st.session_state.history.append({"question": question, "outcome": outcome})

st.sidebar.markdown("**Question history**")
for item in st.session_state.history:
    st.sidebar.markdown("%s  \n*%s*" % (item["question"], item["outcome"]))
    st.sidebar.divider()
