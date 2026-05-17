from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_community.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

llm = ChatOllama(model="llama3.2")

# 1. Your custom documents (could be PDFs, text files, anything)
docs = [
    Document(page_content="Navya is a software engineer based in Bengaluru. She loves Python and is learning LangChain."),
    Document(page_content="LangChain is a framework for building LLM applications. It supports chains, agents, and RAG."),
    Document(page_content="Bengaluru is known as the Silicon Valley of India. It has a thriving tech startup ecosystem."),
]

# 2. Split into chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)
chunks = splitter.split_documents(docs)

# 3. Embed and store in a vector database
embeddings = OllamaEmbeddings(model="llama3.2")
vectorstore = Chroma.from_documents(chunks, embeddings)
retriever = vectorstore.as_retriever()

# 4. RAG prompt 
rag_prompt = ChatPromptTemplate.from_messages([
    ("system", """Answer the question using only the context below.
If the answer isn't in the context, say 'I don't know'.

Context: {context}"""),
    ("human", "{question}")
])

# 5. RAG chain
def format_docs(docs):
    return "\n".join(doc.page_content for doc in docs)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | rag_prompt
    | llm
    | StrOutputParser()
)

# Ask questions about YOUR documents
print(rag_chain.invoke("Where is Navya based?"))
print(rag_chain.invoke("What is Bengaluru known for?"))
print(rag_chain.invoke("What is the capital of Japan?"))  # Not in docs — should say I don't know 