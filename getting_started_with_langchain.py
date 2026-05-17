from langchain_ollama import ChatOllama
llm = ChatOllama(model="llama3.2")

response = llm.invoke("What is the capital of France?")
print(response.content)
# → Paris 

from langchain_ollama import ChatOllama 
from langchain_core.prompts import ChatPromptTemplate 
from langchain_core.output_parsers import StrOutputParser  

llm = ChatOllama(model="llama3.2")

# 1. Basic invoke
response = llm.invoke("What is the capital of France?")
print("Basic:", response.content)

# 2. Prompt template
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert in {topic}. Answer concisely."),
    ("human", "{question}")
])

# 3. Chain with |
chain = prompt | llm | StrOutputParser()

result = chain.invoke({
    "topic": "astronomy",
    "question": "How big is the sun compared to Earth?"
})
print("Chain:", result) 

# 4. Joke generator
joke_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a stand-up comedian. Keep jokes short and punchy."),
    ("human", "Tell me a joke about {subject}")
]) 

joke_chain = joke_prompt | llm | StrOutputParser()
print("Joke:", joke_chain.invoke({"subject": "Python programming"}))