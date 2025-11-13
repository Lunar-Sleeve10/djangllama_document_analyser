import os
from django.conf import settings
from django.core.files.storage import default_storage
from django.shortcuts import render
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status

from langchain_ollama import OllamaLLM  # <-- UPDATED
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma  # <-- UPDATED

DB_DIR = "./db"
EMBEDDINGS = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

def get_rag_chain():
    vectorstore = Chroma(
        persist_directory=DB_DIR, 
        embedding_function=EMBEDDINGS
    )
    
    retriever = vectorstore.as_retriever()
    
    template = """You are an assistant. 
    Use the following pieces of context to answer the question. 
    If you don't know the answer, just say that you don't know.
    
    Context: {context} 
    
    Question: {question} 
    
    Answer:
    """
    prompt = PromptTemplate.from_template(template)
    
    llm = OllamaLLM(model="mistral") # <-- UPDATED

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return rag_chain

def process_document_sync(filepath, original_filename):
    print(f"Starting to process file: {original_filename}")
    
    _, extension = os.path.splitext(filepath)
    if extension == ".pdf":
        loader = PyPDFLoader(filepath)
    else:
        loader = TextLoader(filepath)
        
    docs = loader.load()
    
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)
    
    if not splits:
        print(f"File {original_filename} was empty, nothing to do.")
        return False
        
    vectorstore = Chroma(
        persist_directory=DB_DIR, 
        embedding_function=EMBEDDINGS
    )
    
    vectorstore.add_documents(documents=splits)
    vectorstore.persist()
    
    print(f"Finished processing {original_filename}. The AI is ready.")
    return True


class ChatInterfaceView(APIView):
    def get(self, request):
        return render(request, "index.html")

class ChatAPIView(APIView):
    def post(self, request):
        question = request.data.get('question', None)
        
        if not question:
            return Response(
                {"error": "No 'question' provided"}, 
                status=status.HTTP_400_BAD_REQUEST
            )
        
        try:
            rag_chain = get_rag_chain()
            answer = rag_chain.invoke(question)
            return Response({"answer": answer}, status=status.HTTP_200_OK)
        except Exception as e:
            if "does not exist" in str(e):
                return Response(
                    {"answer": "I don't have any documents in my memory yet. Please upload one first!"}, 
                    status=status.HTTP_200_OK
                )
            return Response(
                {"error": f"Hmm, something went wrong: {str(e)}"},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )

class FileUploadView(APIView):
    def post(self, request):
        file_obj = request.FILES.get('file', None)
        
        if not file_obj:
            return Response(
                {"error": "No file was sent"},
                status=status.HTTP_400_BAD_REQUEST
            )
        
        filepath = os.path.join('uploads', file_obj.name)
        saved_path = default_storage.save(filepath, file_obj)
        full_path = os.path.join(settings.BASE_DIR, saved_path)
        
        try:
            process_document_sync(full_path, file_obj.name)
            
            return Response(
                {"message": f"All done! I've finished reading '{file_obj.name}'."},
                status=status.HTTP_201_CREATED
            )
        except Exception as e:
            return Response(
                {"error": f"I had trouble reading that file: {str(e)}"},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )