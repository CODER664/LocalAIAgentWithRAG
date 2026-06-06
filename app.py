import streamlit as st
from vector import retriever
from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate

# 1. Page Config
st.set_page_config(page_title="Pizza Critic AI", page_icon="🍕")
st.title("🍕 Pizza Critic RAG Agent")

# 2. Initialize Model
model = OllamaLLM(model="llama3.2:1b", temperature=0)
template = """
You are a restaurant critic assistant. Use ONLY the provided reviews to answer.
If the answer is not in the reviews, say so.

CONTEXT: {reviews}
QUESTION: {question}
"""
prompt = ChatPromptTemplate.from_template(template)
chain = prompt | model

# 3. Chat Interface
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User Input
if prompt_input := st.chat_input("Ask about the pizza..."):
    # Display user message
    st.session_state.messages.append({"role": "user", "content": prompt_input})
    with st.chat_message("user"):
        st.markdown(prompt_input)

    # Retrieval and Generation
    with st.spinner("Analyzing reviews..."):
        reviews = retriever.invoke(prompt_input)
        response = chain.invoke({"reviews": reviews, "question": prompt_input})
        
    # Display assistant response
    with st.chat_message("assistant"):
        st.markdown(response)
        # Optional: Show what was retrieved in a 'sidebar' or 'expander'
        with st.expander("View Source Documents"):
            for r in reviews:
                st.text(r.page_content[:100] + "...")
    
    st.session_state.messages.append({"role": "assistant", "content": response})