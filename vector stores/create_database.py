# load pdf
#split into chunks
# create the embeddings
# store into chromadb
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from dotenv import load_dotenv
load_dotenv()

data = PyPDFLoader("document loaders/genai_notes.pdf")
docs = data.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=10
)

chunks = splitter.split_documents(docs)

embedding_model = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001",)

vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    persist_directory="new-gemini-db"
)