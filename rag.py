from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from dotenv import load_dotenv
from pathlib import Path
import os

load_dotenv(dotenv_path=Path(__file__).parent / ".env")

SYSTEM_PROMPT = """You are a helpful assistant that answers questions based on the provided document context.
Always answer based on the context provided. If the answer is not in the context, say 'I could not find that information in the document.'
Be concise and clear in your answers."""


def load_pdf(filepath: str):
    """Load and split PDF into chunks."""
    loader = PyPDFLoader(filepath)
    documents = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    chunks = splitter.split_documents(documents)
    return chunks


def create_vector_store(chunks):
    """Convert chunks to embeddings and store in FAISS."""
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )
    vector_store = FAISS.from_documents(chunks, embeddings)
    return vector_store


def create_chain(vector_store):
    """Create LLM with retriever."""
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0,
        api_key=str(os.environ.get("GROQ_API_KEY")).strip()
    )
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    return llm, retriever


def ask_question(chain_tuple, question: str, chat_history: list) -> str:
    """Ask a question to the PDF with memory."""
    llm, retriever = chain_tuple

    # Get relevant chunks
    docs = retriever.invoke(question)
    context = "\n\n".join([doc.page_content for doc in docs])

    # Build messages with history
    messages = [SystemMessage(content=SYSTEM_PROMPT)]
    for human_msg, ai_msg in chat_history:
        messages.append(HumanMessage(content=human_msg))
        messages.append(AIMessage(content=ai_msg))

    messages.append(HumanMessage(content=f"Context:\n{context}\n\nQuestion: {question}"))

    try:
        response = llm.invoke(messages)
        return response.content
    except Exception as e:
        return f"⚠️ Error: {str(e)}"