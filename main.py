import argparse
import csv
import os
import shutil
import warnings
from pathlib import Path

from dotenv import load_dotenv

warnings.filterwarnings("ignore", category=DeprecationWarning)
from langchain_chroma import Chroma
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# load env
load_dotenv()

# config
DATA_DIR = "./data"
DB_DIR = "./chroma_db"
EMBEDDING_MODEL = "nomic-embed-text"
LLM_MODEL = "gemini-3.5-flash"

# load all pdfs in directory
def load_all_pdfs_in_directory(directory_path: str):
    all_documents = []
    pdf_paths = Path(directory_path).rglob("*.pdf")

    for pdf_path in pdf_paths:
        print(f"  -> Parsing: {pdf_path.name}")
        try:
            loader = PyPDFLoader(str(pdf_path))
            docs = loader.load()
            all_documents.extend(docs)
        except Exception as e:
            print(f"  -> Error loading {pdf_path.name}: {e}")

    return all_documents

# setup chain for chat and evaluate
def setup_qa_chain():
    if not os.path.exists(DB_DIR):
        print("Error: Database not found. Please run 'python main.py ingest' first.")
        return None

    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        print("Error: GOOGLE_API_KEY not found in .env file.")
        return None

    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    vectorstore = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
    
    chroma_retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    
    db_data = vectorstore.get()
    docs = [Document(page_content=txt, metadata=meta) for txt, meta in zip(db_data["documents"], db_data["metadatas"])]
    bm25_retriever = BM25Retriever.from_documents(docs)
    bm25_retriever.k = 3

    ensemble_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, chroma_retriever],
        weights=[0.5, 0.5]
    )

    llm = ChatGoogleGenerativeAI(model=LLM_MODEL, google_api_key=api_key)

    prompt = ChatPromptTemplate.from_template("""
    You are a helpful, professional AI assistant. Your task is to answer the user's question based strictly on the provided context documents.
    
    Guidelines:
    1. Base your answer ONLY on the information in the <context> below.
    2. If the context does not contain the answer, politely state: "I could not find information regarding this in the provided documents."
    3. Use formatting (bullet points, bold text) to make your answer easy to read.

    <context>
    {context}
    </context>

    Question: {input}
    Answer:
    """)

    combine_docs_chain = create_stuff_documents_chain(llm, prompt)
    return create_retrieval_chain(ensemble_retriever, combine_docs_chain)


# main ingest funciton
def ingest_documents():
    print(f"\nChecking data folder: {DATA_DIR}")
    if not os.path.exists(DATA_DIR) or not os.listdir(DATA_DIR):
        print("Error: No PDFs found in the 'data' folder.")
        return

    if os.path.exists(DB_DIR):
        print("Removing old database...")
        shutil.rmtree(DB_DIR)

    print("Loading and splitting documents...")



    documents = load_all_pdfs_in_directory(DATA_DIR)

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=200,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    chunks = text_splitter.split_documents(documents)

    print(f"Generating embeddings for {len(chunks)} chunks...")
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    Chroma.from_documents(documents=chunks, embedding=embeddings, persist_directory=DB_DIR)

    print("\nDatabase built. You can now run: 'python main.py chat'")

# main chat function
def start_chat():
    qa_chain = setup_qa_chain()
    if not qa_chain:
        return

    print("\n" + "="*50)
    print("General RAG Assistant (Hybrid Search)")
    print("Type 'exit' or 'quit' to close the program.")
    print("="*50)

    while True:
        user_query = input("\nYour Question: ")
        if user_query.lower() in ['exit', 'quit']:
            break

        print("\nAnswer:")
        for chunk in qa_chain.stream({"input": user_query}):
            if "answer" in chunk:
                print(chunk["answer"], end="", flush=True)
        print("\n" + "-"*50)


# main evaluate function
def evaluate_system():
    print("Loading AI Models and Hybrid Search Index for Evaluation...")
    qa_chain = setup_qa_chain()
    
    if not qa_chain:
        return

    # Default test questions for a general-purpose system
    test_questions = [
        "What is the main topic of these documents?",
        "Can you summarize the key procedures mentioned?",
        "Who is the target audience for these guidelines?",
        "What are the specific requirements or numbers listed?",
        "How much does a commercial license cost?" # fallback test
    ]

    output_file = "evaluation_results.csv"
    print(f"\nStarting evaluation for {len(test_questions)} questions...")

    with open(output_file, mode="w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["Question", "AI Answer", "Context 1", "Context 2", "Context 3"])
        
        for i, question in enumerate(test_questions, 1):
            print(f"[{i}/{len(test_questions)}] Processing: {question}")
            
            response = qa_chain.invoke({"input": question})
            
            answer = response["answer"]
            contexts = response["context"]
            
            c1 = contexts[0].page_content if len(contexts) > 0 else "N/A"
            c2 = contexts[1].page_content if len(contexts) > 1 else "N/A"
            c3 = contexts[2].page_content if len(contexts) > 2 else "N/A"
            
            writer.writerow([question, answer, c1, c2, c3])

    print(f"\n Evaluation results saved to {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="A General-Use Local RAG System.")
    parser.add_argument(
        "command",
        choices=["ingest", "chat", "evaluate"],
        help="Use 'ingest' to process documents in the /data folder. Use 'chat' to start querying. Use 'evaluate' to evaluate."
    )

    args = parser.parse_args()

    if args.command == "ingest":
        ingest_documents()
    elif args.command == "chat":
        start_chat()
    elif args.command == "evaluate":
        evaluate_system()
