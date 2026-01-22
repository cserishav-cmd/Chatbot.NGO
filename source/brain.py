import os
import re
import unicodedata
from dotenv import load_dotenv
from typing import List

from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_text_splitters import RecursiveCharacterTextSplitter

import langchain
import langchain_core
import langchain_community

def clean_text(text: str) -> str:
    """
    Clean text for HuggingFace embedding by performing several normalization steps:
    - Normalizes Unicode characters to their closest ASCII representation.
    - Removes control and other non-printable ASCII characters.
    - Replaces unknown symbols (like '?' or '□') with a single space.
    - Collapses multiple spaces and newlines into a single space.

    This function ensures text is clean and standardized, which is crucial for
    consistent and effective embedding generation.

    Args:
        text (str): The input text string to be cleaned.

    Returns:
        str: The cleaned text string.
    """
    if not isinstance(text, str):
        text = str(text)
    # Normalize Unicode (e.g., accents, smart quotes)
    text = unicodedata.normalize("NFKD", text)
    # Remove non-printable characters (keep ASCII only)
    text = re.sub(r"[^\x00-\x7F]+", " ", text)
    # Remove leftover control characters or artifacts
    text = re.sub(r"[\r\n\t]+", " ", text)
    # Collapse multiple spaces
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip()


def download_embeddings() -> HuggingFaceEmbeddings:
    """
    Downloads and initializes the HuggingFace embeddings model.

    This function uses the 'sentence-transformers/all-MiniLM-L6-v2' model
    to create embeddings, which are numerical representations of text.
    These embeddings are crucial for comparing text similarity in vector stores.

    Returns:
        HuggingFaceEmbeddings: An initialized HuggingFaceEmbeddings object.
    """
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    embeddings = HuggingFaceEmbeddings(
        model_name=model_name
    )
    return embeddings

    
# Load environment variables from .env file
load_dotenv()

# Initialize embedding model
embedding = download_embeddings()

# Load the pre-trained FAISS index from the specified paths
# Get the absolute path to the faiss_index directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAISS_INDEX_PATH = os.path.join(BASE_DIR, "faiss_index")

docsearch = FAISS.load_local(
    folder_path=FAISS_INDEX_PATH,
    embeddings=embedding,
    index_name="index", # This corresponds to index.faiss
    allow_dangerous_deserialization=True
)

# Configure the retriever
retriever = docsearch.as_retriever(
    search_type="similarity",
    search_kwargs={
        "k": 3
    }
)