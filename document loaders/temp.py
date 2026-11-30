from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

rec_splitter = RecursiveCharacterTextSplitter(
    chunk_size=10,
    chunk_overlap=0
)

text = PyPDFLoader("document loaders/genai_notes.pdf")
data = text.load()

chunks = rec_splitter.split_documents(data)

for i in chunks:
    print(i.page_content)
    print()
    print()