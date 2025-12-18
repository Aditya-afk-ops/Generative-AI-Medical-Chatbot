from src.helper import load_pdf, text_split, download_hugging_face_embeddings
from langchain_pinecone import PineconeVectorStore
from dotenv import load_dotenv
import os

# --- PROXY FIX (Keep this at the top) ---
os.environ['HTTP_PROXY'] = ''
os.environ['HTTPS_PROXY'] = ''
os.environ['http_proxy'] = ''
os.environ['https_proxy'] = ''

load_dotenv()

# Setup API Key
PINECONE_API_KEY = os.environ.get('PINECONE_API_KEY')
os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY  # Ensure library sees it

# Load and Split Data
extracted_data = load_pdf("data/")
text_chunks = text_split(extracted_data)
embeddings = download_hugging_face_embeddings()

# --- IMPORTANT CONFIGURATION ---
# Based on your screenshot, your index is named "newindex". 
# Ensure this matches exactly what is in your Pinecone Console.
index_name = "newindex" 

# Create Embeddings and Push to Pinecone (New Method)
# This replaces pinecone.init and Pinecone.from_texts
docsearch = PineconeVectorStore.from_texts(
    texts=[t.page_content for t in text_chunks],
    embedding=embeddings,
    index_name=index_name
)

print(f"Successfully stored embeddings to index: {index_name}")