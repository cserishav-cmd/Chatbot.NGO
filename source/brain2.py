import os
import re
import unicodedata
from dotenv import load_dotenv
from langchain_community.document_loaders import WebBaseLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load environment variables
load_dotenv()

def clean_text(text: str) -> str:
    """
    Clean text for HuggingFace embedding by performing several normalization steps.
    """
    if not isinstance(text, str):
        text = str(text)
    # Normalize Unicode
    text = unicodedata.normalize("NFKD", text)
    # Remove non-printable characters
    text = re.sub(r"[^\x00-\x7F]+", " ", text)
    # Remove leftover control characters
    text = re.sub(r"[\r\n\t]+", " ", text)
    # Collapse multiple spaces
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip()

def download_embeddings() -> HuggingFaceEmbeddings:
    """
    Downloads and initializes the HuggingFace embeddings model.
    """
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    embeddings = HuggingFaceEmbeddings(
        model_name=model_name
    )
    return embeddings

def get_web_retriever():
    """
    Loads content from the configured WEB_URL, splits it, creates an ephemeral
    FAISS vector store, and returns a retriever.
    """
    web_url = os.getenv("WEB_URL")
    if not web_url:
        print("Warning: WEB_URL not set in .env")
        return None

    try:
        # Load content from the web with User-Agent to avoid 403/Connection blocks
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
        }
        loader = WebBaseLoader(web_url, header_template=headers)
        # Verify if SSL check is needed, usually safer to default unless local
        # loader.requests_kwargs = {'verify': False} 
        docs = loader.load()

        # Clean the text in the documents
        for doc in docs:
            doc.page_content = clean_text(doc.page_content)

        # Split the documents
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        splits = text_splitter.split_documents(docs)

        if not splits:
            print("No content loaded from web.")
            return None

        # Create vector store
        embeddings = download_embeddings()
        vectorstore = FAISS.from_documents(splits, embeddings)

        # Create retriever
        retriever = vectorstore.as_retriever(
             search_type="similarity",
             search_kwargs={"k": 3}
        )
        return retriever

    except Exception as e:
        print(f"Error loading web content: {e}")
        return None

# Initialize the retriever purely for export
web_retriever = get_web_retriever()
