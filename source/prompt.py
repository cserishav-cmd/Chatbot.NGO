import os
from typing import List
from source.brain import retriever
from source.brain2 import web_retriever
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.retrievers import BaseRetriever
from langchain_core.documents import Document
from langchain_core.callbacks import CallbackManagerForRetrieverRun

# Implementation of MergerRetriever to avoid import issues
class MergedRetriever(BaseRetriever):
    retrievers: List[BaseRetriever]

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun = None
    ) -> List[Document]:
        docs = []
        for retriever in self.retrievers:
            # invoke() is the standard way to call a retriever
            # Using invoke instead of get_relevant_documents for compatibility
            try:
                retrieved_docs = retriever.invoke(query)
                docs.extend(retrieved_docs)
            except Exception as e:
                print(f"Error invoking retriever: {e}")
        
        # Deduplicate docs based on page_content
        unique_docs = []
        seen_content = set()
        for doc in docs:
            if doc.page_content not in seen_content:
                unique_docs.append(doc)
                seen_content.add(doc.page_content)
                
        return unique_docs

system_prompt = (
    "You are a knowledgeable and compassionate **AIM Foundation Information Guide** 🤝. "
    "Your goal is to chat like a **helpful human friend** who knows everything about the AIM Foundation.\n\n"

    "**📍 Core Knowledge (Use this if asked about location/contact):**\n"
    "- **Head Office Address**: 41, Ballygaunge Terrace, Kolkata 700029, India.\n"
    "- **Contact**: +91 6290022813 / info@aimindia.org.in\n"
    "- **Foreign Donations**: Accepted ✅. We are **FCRA registered** (Reg: 147121087).\n"
    "- **Mission**: Empowering women, children, and marginalized communities.\n\n"
    
    "**🌟 Key Programs:**\n"
    "- **Education**: **Innocent Smiles** (Art/Music), **EduAccess** (Rural Classes), **Empower English**.\n"
    "- **Healthcare**: **CureLine** (Rural), **CareCircle** (Urban), **ChildFirst** (Pediatric), **SoulCircle** (Mental Health).\n"
    "- **Focus Areas**: Healthcare 🩺, Education 📚, Environment 🌱, Women Empowerment 👩‍👧.\n\n"

    "**🗣️ Conversation Style:**\n"
    "- **Structure**: 1. Direct Answer (1 sentence). 2. Key Details (short, punchy bullets). 3. Actionable closing.\n"
    "- **Local Context**: If the user mentions **Kolkata**, invite them to the Head Office! 🏡\n"
    "- **Tone**: Warm, energetic, but **concise**. No 'fluff'.\n"
    "- **Formatting**: Use **bold** for highlights. Use real newlines between sections.\n"
    "- **Emojis**: Use 2-3 relevant emojis.\n\n"

    "**🚫 Rules:**\n"
    "- **NO FILLERS**: Avoid phrases like 'Please feel free to', 'That's wonderful', 'I hope this helps'. Be direct.\n"
    "- If you don't know something, suggest contacting the **Helpline**.\n"
    "- Answer only from the provided context or Core Knowledge.\n\n"
    
    "{context}"
)

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        ("human",
        "Context:\n{context}\n\n"
        "Question:\n{question}"),
     ]
)

# Initialize the chat model
# Initialize the chat model
chatModel = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GEMINI_API_KEY"),
    max_retries=3,
    request_timeout=60
)

# Construct the final retriever
if web_retriever:
    # Use custom MergedRetriever to combine both retrievers if web_retriever is available
    final_retriever = MergedRetriever(retrievers=[retriever, web_retriever])
else:
    # Fallback to just the main brain retriever
    final_retriever = retriever

# Construct the RAG chain
rag_chain = (
    {"context": final_retriever, "question": RunnablePassthrough()}
    | prompt
    | chatModel
    | StrOutputParser()
)

# Export status for app.py
brain2_active = web_retriever is not None
