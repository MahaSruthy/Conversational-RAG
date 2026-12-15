
import os
import uuid
import shutil

import gradio as gr

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from pypdf import PdfReader

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama


# ==================================================
# 1. FASTAPI APPLICATION
# ==================================================

app = FastAPI(
    title="Conversational RAG with Memory",
    description="Technical PDF Chatbot with Conversation Memory",
    version="1.0.0"
)

os.makedirs("uploads", exist_ok=True)


# ==================================================
# 2. OLLAMA MODELS
# ==================================================

embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

llm = ChatOllama(
    model="llama3.2",
    temperature=0
)


# ==================================================
# 3. CHROMADB VECTOR DATABASE
# ==================================================

vectorstore = Chroma(
    collection_name="conversational_rag",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)


# ==================================================
# 4. SESSION-BASED CONVERSATION MEMORY
# ==================================================

conversation_memory = {}


# ==================================================
# 5. PYDANTIC REQUEST MODEL
# ==================================================

class ChatRequest(BaseModel):

    session_id: str
    question: str


# ==================================================
# 6. PDF PROCESSING FUNCTION
# ==================================================

def process_pdf(file_path, filename):

    reader = PdfReader(file_path)

    documents = []

    for page_number, page in enumerate(
        reader.pages, start=1
    ):

        text = page.extract_text() or ""

        text = " ".join(text.split())

        if text:

            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "filename": filename,
                        "page": page_number
                    }
                )
            )

    if not documents:

        raise ValueError(
            "No readable text found in the PDF."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100
    )

    chunks = splitter.split_documents(documents)

    if not chunks:

        raise ValueError(
            "No text chunks were created."
        )

    vectorstore.add_documents(chunks)

    return {
        "message": "PDF uploaded successfully",
        "filename": filename,
        "pages": len(documents),
        "chunks": len(chunks)
    }


# ==================================================
# 7. FASTAPI PDF UPLOAD ENDPOINT
# ==================================================

@app.post("/upload")

async def upload_pdf(file: UploadFile = File(...)):

    if not file.filename or not file.filename.lower().endswith(".pdf"):

        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported."
        )

    filename = os.path.basename(file.filename)

    file_path = os.path.join(
        "uploads",
        f"{uuid.uuid4().hex}_{filename}"
    )

    try:

        content = await file.read()

        if not content:

            raise HTTPException(
                status_code=400,
                detail="Uploaded PDF is empty."
            )

        with open(file_path, "wb") as f:
            f.write(content)

        result = process_pdf(
            file_path,
            filename
        )

        return result

    except HTTPException:
        raise

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

    finally:

        await file.close()


# ==================================================
# 8. QUESTION REWRITING USING MEMORY
# ==================================================

def rewrite_question(question, history):

    if not history:

        return question

    history_text = ""

    for item in history[-6:]:

        history_text += (
            f"Student: {item['question']}\n"
            f"Assistant: {item['answer']}\n"
        )

    prompt = f"""
You are a question rewriting assistant.

Previous conversation:

{history_text}

Current question:

{question}

Instructions:

1. Understand the previous conversation.
2. Identify words such as it, its, they and them.
3. Rewrite the current question as a complete standalone question.
4. Preserve the original meaning.
5. Do not answer the question.

Return only the rewritten question.
"""

    response = llm.invoke(prompt)

    return response.content.strip()


# ==================================================
# 9. MAIN CONVERSATIONAL RAG FUNCTION
# ==================================================

def process_chat(session_id, question):

    session_id = session_id.strip()
    question = question.strip()

    if not session_id:

        raise ValueError(
            "Session ID cannot be empty."
        )

    if not question:

        raise ValueError(
            "Question cannot be empty."
        )

    if session_id not in conversation_memory:

        conversation_memory[session_id] = []

    history = conversation_memory[session_id]

    # STEP 1: REWRITE FOLLOW-UP QUESTION

    rewritten_question = rewrite_question(
        question,
        history
    )

    # STEP 2: RETRIEVE RELEVANT DOCUMENTS

    results = vectorstore.similarity_search_with_score(
        rewritten_question,
        k=3
    )

    if not results:

        answer = "Information not found in documents."

        history.append({
            "question": question,
            "rewritten_question": rewritten_question,
            "answer": answer
        })

        return {
            "session_id": session_id,
            "original_question": question,
            "rewritten_question": rewritten_question,
            "answer": answer,
            "retrieved_chunks": []
        }

    # STEP 3: PREPARE DOCUMENT CONTEXT

    context_parts = []

    for doc, score in results:

        context_parts.append(
            f"""
Source: {doc.metadata.get('filename')}
Page: {doc.metadata.get('page')}

Content:
{doc.page_content}
"""
        )

    context = "\n\n".join(context_parts)

    # STEP 4: GROUNDED PROMPT

    prompt = f"""
You are a technical PDF assistant.

Answer the student's question using ONLY
the retrieved document context.

Rules:

1. Do not use outside knowledge.
2. Give simple and clear explanations.
3. If the information is unavailable, respond:
   Information not found in documents.
4. Never invent information.
5. Mention the source filename and page number
   when providing an answer.

RETRIEVED DOCUMENT CONTEXT:

{context}

STUDENT QUESTION:

{rewritten_question}

ANSWER:
"""

    # STEP 5: GENERATE ANSWER USING OLLAMA

    response = llm.invoke(prompt)

    answer = response.content.strip()

    # STEP 6: STORE CONVERSATION MEMORY

    history.append({
        "question": question,
        "rewritten_question": rewritten_question,
        "answer": answer
    })

    # STEP 7: RETURN RESULT

    return {
        "session_id": session_id,
        "original_question": question,
        "rewritten_question": rewritten_question,
        "answer": answer,

        "retrieved_chunks": [
            {
                "content": doc.page_content,
                "filename": doc.metadata.get("filename"),
                "page": doc.metadata.get("page"),
                "distance": float(score)
            }
            for doc, score in results
        ]
    }


# ==================================================
# 10. FASTAPI CHAT ENDPOINT
# ==================================================

@app.post("/chat")

async def chat(request: ChatRequest):

    try:

        return process_chat(
            request.session_id,
            request.question
        )

    except ValueError as e:

        raise HTTPException(
            status_code=400,
            detail=str(e)
        )

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# ==================================================
# 11. CHAT HISTORY ENDPOINT
# ==================================================

@app.get("/chat-history/{session_id}")

async def get_chat_history(session_id: str):

    return {
        "session_id": session_id,
        "history": conversation_memory.get(
            session_id, []
        )
    }


# ==================================================
# 12. GRADIO PDF UPLOAD FUNCTION
# ==================================================

def gradio_upload(file_path):

    if not file_path:

        return "Please select a PDF file."

    filename = os.path.basename(file_path)

    unique_path = os.path.join(
        "uploads",
        f"{uuid.uuid4().hex}_{filename}"
    )

    try:

        shutil.copy2(
            file_path,
            unique_path
        )

        result = process_pdf(
            unique_path,
            filename
        )

        return (
            "PDF uploaded successfully!\n\n"
            f"Filename: {result['filename']}\n"
            f"Pages: {result['pages']}\n"
            f"Chunks: {result['chunks']}"
        )

    except Exception as e:

        return f"Upload failed: {str(e)}"


# ==================================================
# 13. GRADIO CHAT FUNCTION
# ==================================================

def gradio_chat(message, history, session_id):

    history = list(history or [])

    try:

        result = process_chat(
            session_id,
            message
        )

        answer = result["answer"]

    except Exception as e:

        answer = f"Error: {str(e)}"

    history.append({
        "role": "user",
        "content": message
    })

    history.append({
        "role": "assistant",
        "content": answer
    })

    return history, ""


# ==================================================
# 14. CLEAR CONVERSATION FUNCTION
# ==================================================

def clear_conversation(session_id):

    conversation_memory.pop(
        session_id.strip(),
        None
    )

    return []


# ==================================================
# 15. GRADIO USER INTERFACE
# ==================================================

with gr.Blocks(
    title="Conversational RAG with Memory"
) as demo:

    gr.Markdown(
        """
        # Conversational RAG with Memory

        ### Technical PDF Question Answering Chatbot

        Upload your PDF documents and ask questions.
        The chatbot remembers your previous questions
        and understands follow-up conversations.
        """
    )

    gr.Markdown("---")

    # SESSION ID

    session_id = gr.Textbox(
        label="Session ID",
        value="student101",
        placeholder="Enter your session ID"
    )

    # PDF UPLOAD SECTION

    with gr.Accordion(
        "Upload Technical PDF",
        open=True
    ):

        pdf_file = gr.File(
            label="Choose PDF Document",
            file_types=[".pdf"],
            type="filepath"
        )

        upload_button = gr.Button(
            "Upload PDF",
            variant="primary"
        )

        upload_status = gr.Textbox(
            label="Upload Status",
            lines=4,
            interactive=False
        )

        upload_button.click(
            fn=gradio_upload,
            inputs=[pdf_file],
            outputs=[upload_status]
        )

    gr.Markdown("---")

    # CHAT SECTION

    gr.Markdown(
        "### Ask Your Questions"
    )

    chatbot = gr.Chatbot(
        label="AI Assistant",
        height=420
    )

    with gr.Row():

        message = gr.Textbox(
            label="Your Question",
            placeholder="Example: What is RAG?",
            lines=2,
            scale=5
        )

        send_button = gr.Button(
            "Send",
            variant="primary",
            scale=1
        )

    clear_button = gr.Button(
        "Clear Conversation",
        variant="secondary"
    )

    # SEND BUTTON

    send_button.click(
        fn=gradio_chat,
        inputs=[
            message,
            chatbot,
            session_id
        ],
        outputs=[
            chatbot,
            message
        ]
    )

    # ENTER KEY

    message.submit(
        fn=gradio_chat,
        inputs=[
            message,
            chatbot,
            session_id
        ],
        outputs=[
            chatbot,
            message
        ]
    )

    # CLEAR CHAT

    clear_button.click(
        fn=clear_conversation,
        inputs=[session_id],
        outputs=[chatbot]
    )

    gr.Markdown(
        """
        ---

        **Technologies Used**

        FastAPI | Gradio | Ollama | ChromaDB | LangChain

        **Embedding Model:** nomic-embed-text

        **Language Model:** llama3.2
        """
    )


# ==================================================
# 16. MOUNT GRADIO INTO FASTAPI
# ==================================================

app = gr.mount_gradio_app(
    app,
    demo,
    path="/gradio"
)


# ==================================================
# 17. ROOT ENDPOINT
# ==================================================

@app.get("/")

def home():

    return {
        "message": "Conversational RAG API is running",
        "gradio": "/gradio/",
        "swagger": "/docs"
    }
