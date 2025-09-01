from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.llms import Ollama
import streamlit as st
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

# Define prompt
prompts = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    ("user", "Question: {question}")
])

# Streamlit UI
st.title("My Chatbot using LLaMA2")
user_input = st.text_input("Search the topic")

# LLM (Ollama with llama2 model)
llm = Ollama(model="llama2")

# Output parser
output = StrOutputParser()

# Chain
chain = prompts | llm | output

# Run chatbot
if user_input:
    response = chain.invoke({"question": user_input})
    st.write(response)
