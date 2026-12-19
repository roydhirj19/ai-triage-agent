from pathlib import Path
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Resolves to E:\ai-triage-agent\data\policies.txt no matter where you run Python from
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "policies.txt"

def get_retriever():
    loader = TextLoader(str(DATA_PATH), encoding="utf-8")
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
    chunks = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore.as_retriever(search_kwargs={"k": 2})

if __name__ == "__main__":
    retriever = get_retriever()
    results = retriever.invoke("How many days do I have for a refund?")
    for r in results:
        print(r.page_content)
        print("---")