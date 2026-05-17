from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

llm = ChatOllama(model="llama3.2")
parser = StrOutputParser()

# Step 1: Generate a concept explanation
explain_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a teacher. Explain concepts simply in 2-3 sentences."),
    ("human", "Explain {concept}")
])

# Step 2: Turn that explanation into a quiz question
quiz_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a quiz maker. Given an explanation, write one multiple choice question with 4 options."),
    ("human", "{explanation}")
])

# Chain them together — output of chain1 becomes input of chain2
chain1 = explain_prompt | llm | parser
chain2 = quiz_prompt | llm | parser

# Full pipeline
full_chain = chain1 | (lambda explanation: {"explanation": explanation}) | chain2
explanation = chain1.invoke({"concept": "black holes"})
print("=== EXPLANATION ===")
print(explanation) 

result = full_chain.invoke({"concept": "black holes"})
print(result) 