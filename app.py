import streamlit as st
from backend import create_qa_chain

st.set_page_config(page_title="Chat with PDF",page_icon="")

st.title("Chat with your PDF")
st.write("Upload a PDF and ask questions!")

uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])

if uploaded_file:
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.read())

    qa = create_qa_chain("temp.pdf")
    question = st.text_input("Ask a question about the PDF:")

    if question:
        answer = qa.run(question)
        st.success(answer)
