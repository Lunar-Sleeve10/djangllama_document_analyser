from langchain_community.llms import Ollama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# --- Make sure Ollama is running! ---

print("Connecting to local Ollama (mistral)...")

# 1. Initialize the Ollama model
try:
    llm = Ollama(model="mistral")
except Exception as e:
    print(f"Error: Could not connect to Ollama.")
    print("Please make sure Ollama is running and the 'mistral' model is pulled.")
    print(f"Details: {e}")
    exit()

# 2. Create a simple prompt template
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    ("user", "{input}")
])

# 3. Create the processing chain
chain = prompt | llm | StrOutputParser()

# 4. Ask a question!
print("Testing LangChain + Ollama chain...")
print("Asking: 'What is Django?'")

try:
    response = chain.invoke({"input": "What is Django?"})
    print("\n--- RESPONSE ---")
    print(response)
    print("----------------")
    print("\nSuccess! Python, LangChain, and Ollama are connected.")
except Exception as e:
    print(f"Error during chain invocation: {e}")