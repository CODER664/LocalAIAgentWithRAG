import os
import pandas as pd
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

# Get the directory where vector.py is located
base_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(base_dir, "realistic_restaurant_reviews.csv")

# Load data
df = pd.read_csv(csv_path)

# Initialize embedding model
embedding_model = OllamaEmbeddings(model="nomic-embed-text")

# Setup database
db_location = os.path.join(base_dir, "chrome_langchain_db")

# Create vector store
vector_store = Chroma(
    collection_name="restaurant_reviews",
    persist_directory=db_location,
    embedding_function=embedding_model
)

# Only add documents if the collection is empty
if vector_store._collection.count() == 0:
    print("Indexing documents...")
    documents = []
    ids = []
    for i, row in df.iterrows():
        doc = Document(
            page_content=f"Title: {row['Title']}. Review: {row['Review']}",
            metadata={"rating": row["Rating"], "date": row["Date"]}
        )
        documents.append(doc)
        ids.append(str(i))
    vector_store.add_documents(documents=documents, ids=ids)
else:
    print("Database already contains documents.")

# Create retriever
retriever = vector_store.as_retriever(search_kwargs={"k": 5})