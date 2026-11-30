from langchain_community.document_loaders import WebBaseLoader
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
load_dotenv()

url="https://en.wikipedia.org/wiki/Ratan_Tata"
data = WebBaseLoader(url)
docs = data.load()

template = ChatPromptTemplate.from_messages([
    ("system", "You are a WebPage content summarizer your task is to provide a summary of given url. include key points, impact"),
    ("human", "{data}")
])

model = ChatGroq(
    model="openai/gpt-oss-120b",
    max_tokens=2000
)

prompt = template.format_messages(data = docs[0].page_content[:15000])
res = model.invoke(prompt)
print(res.content)