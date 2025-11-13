import bs4
from langchain_community.llms import Ollama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import WebBaseLoader, PyPDFLoader, TextLoader
from langchain_community.embeddings import OllamaEmbeddings, HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.runnables import RunnablePassthrough

# --- Make sure Ollama is running! ---

print("Starting RAG test...")

# 1. Initialize the LLM (Ollama)
# We already know this works from test_ai.py
llm = Ollama(model="mistral")

# 2. Load our document
# Using TextLoader for our sample.txt file
loader = TextLoader("./sample.txt")
docs = loader.load()

print(f"Loaded {len(docs)} document(s).")

# 3. Split the document into chunks
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
splits = text_splitter.split_documents(docs)

print(f"Split document into {len(splits)} chunks.")

# 4. Initialize the Embedding Model
# This will run locally and create the vectors
# It may download the model (e.g., "all-MiniLM-L6-v2") the first time
print("Loading embedding model...")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# 5. Create the Vector Store (ChromaDB)
# This will store the embedded chunks in memory
print("Creating vector store...")
vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings)

# 6. Create the Retriever
# This object knows how to search the vector store
retriever = vectorstore.as_retriever()

# 7. Define the RAG Prompt Template
# This instructs the LLM to answer *only* based on the provided context
template = """You are an assistant for question-answering tasks. 
Use the following pieces of retrieved context to answer the question. 
If you don't know the answer, just say that you don't know. 
Use three sentences maximum and keep the answer concise.

Context: {context} 

Question: {question} 

Answer:
"""
prompt = PromptTemplate.from_template(template)

print("RAG components ready. Building chain...")

# 8. Build the RAG Chain
# This is the magic of LangChain!
# It "chains" all the steps together.

def format_docs(docs):
    # Helper function to join document chunks into a single string
    return "\n\n".join(doc.page_content for doc in docs)

# The chain works like this:
# 1. {"context": retriever, "question": RunnablePassthrough()}
#    - Takes the user's "question"
#    - Passes the "question" to the retriever, which finds relevant docs
#    - Puts those docs into the "context" key
#    - Passes the original "question" through to the "question" key
# 2. | prompt
#    - Takes the "context" and "question" and formats them into the prompt template
# 3. | llm
#    - Sends the formatted prompt to Ollama ("mistral")
# 4. | StrOutputParser()
#    - Cleans up the output into a simple string

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# 9. Test the Chain!
print("Testing RAG chain...")
try:
    question = "What is the djangllama project?"
    response = rag_chain.invoke(question)

    print(f"\n--- Question ---")
    print(question)
    print(f"\n--- Answer ---")
    print(response)

    question = "What is the fox doing?"
    response = rag_chain.invoke(question)

    print(f"\n--- Question ---")
    print(question)
    print(f"\n--- Answer ---")
    print(response)

    question = "What is the capital of France?"
    response = rag_chain.invoke(question)

    print(f"\n--- Question ---")
    print(question)
    print(f"\n--- Answer ---")
    print(response) # This should say "I don't know"

except Exception as e:
    print(f"Error during RAG chain invocation: {e}")