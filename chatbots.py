import os
from dotenv import load_dotenv
load_dotenv()

import streamlit as st
from langchain_community.llms import Ollama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
import io

# LangChain Tracking
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = os.getenv("LANGCHAIN_PROJECT")

st.title(" PDF SUMMARIZER")

# ----------- PDF Upload -------------
uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])

# GEMMA LLM (Faster Model)
llm = Ollama(model="deepseek-r1:latest", temperature=0.6)  # Faster + lighter

# Embeddings (Faster)
embeddings = OllamaEmbeddings(model="nomic-embed-text")

# Prompt template for summary
summary_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Extract concise key points."),
    ("user", "Document Content: {content} Generate a very short, structured summary."),
])

output_parser = StrOutputParser()
summary_chain = summary_prompt | llm | output_parser

def extract_pdf_text(file_path):
    loader = PyPDFLoader(file_path)
    pages = loader.load()
    text = "".join([page.page_content for page in pages])
    return text

def generate_summary_pdf(summary_text):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter)
    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph("Summary Report", styles["Title"]))
    story.append(Spacer(1, 12))

    # Handle line breaks correctly
    clean_text = summary_text.replace("\n", "<br/>")

    story.append(Paragraph(clean_text, styles["BodyText"]))
    story.append(Spacer(1, 12))

    doc.build(story)
    buffer.seek(0)
    return buffer

# ---------- PROCESS PDF ----------
if uploaded_file:
    with st.spinner("Reading PDF..."):
        temp_path = "uploaded.pdf"
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.read())

        pdf_text = extract_pdf_text(temp_path)

    st.success("PDF uploaded successfully!")

    # ----------- Create chunks (Larger for faster RAG) ----------
    splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)
    chunks = splitter.split_text(pdf_text)

    #st.info(f"Document split into {len(chunks)} chunks.")

    # ---------- Vector DB (FAISS) ----------
    
    vector_db = FAISS.from_texts(chunks, embedding=embeddings)

    

    # ---------- Summary Generation ----------
    if st.button("Generate Key Points Summary"):
        with st.spinner("Generating summary "):
            summary_text = summary_chain.invoke({"content": pdf_text})
            st.subheader(" Key Points Summary")
            st.write(summary_text)

            pdf_buffer = generate_summary_pdf(summary_text)
            st.download_button(
                label=" Download Summary as PDF",
                data=pdf_buffer,
                file_name="summary.pdf",
                mime="application/pdf"
            )

    # ---------- PDF Q&A Section ----------
    st.subheader(" Ask Questions about the PDF (Fast Chatbot)")

    user_query = st.text_input("Enter your question:")

    if user_query:
        
        docs = vector_db.similarity_search(user_query, k=3)  # smaller k = faster
        context = "".join([d.page_content for d in docs])

        qa_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a helpful assistant. Answer only based on the provided context and be concise."),
            ("user", f"Context:{context} Question:{user_query} Give a short answer.")
        ])

        qa_chain = qa_prompt | llm | output_parser

        
        answer = qa_chain.invoke({"context": context, "question": user_query})

        st.write("###  Answer")
        st.write(answer)
