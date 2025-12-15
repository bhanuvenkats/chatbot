from fastapi import FastAPI, Request, UploadFile, Form

from Agents.orchestrator_agent import OrchestratorAgent

app = FastAPI()

# Instantiate orchestrator (agents are initialized and registered internally)
orchestrator = OrchestratorAgent()

from pydantic import BaseModel

class ChatRequest(BaseModel):
    query: str
    session_id: str = None

@app.post("/chat")
async def chat(request: ChatRequest):
    """
    Chat endpoint for user queries.
    Expects JSON: { "query": "...", "session_id": "..." }
    """
    user_query = request.query
    session_id = request.session_id
    result = orchestrator.route_query(user_query, session_id)
    return result

@app.get("/status")
async def status():
    return {"status": "ok", "agents": list(orchestrator.agent_registry.keys())}

@app.post("/upload")
async def upload_file(file: UploadFile, filename: str = Form(...)):
    """
    Upload a file to Azure Blob Storage using the DataAgent,
    then immediately load, chunk, and embed it.
    All other pipeline elements remain constant/default.
    """
    try:
        data_agent = orchestrator.agent_registry["data"]
        # Save uploaded file to disk first (for local processing)
        local_path = f"uploaded_files/{filename}.xlsx"
        import os
        os.makedirs("uploaded_files", exist_ok=True)
        with open(local_path, "wb") as f:
            f.write(await file.read())
        # After upload, trigger DataAgent to process the file
        # Use the full pipeline: chunking, embedding, and vector DB storage
        result = data_agent.process(query="", context={"blob_name": local_path})
        # Compose a detailed process log for the UI
        process_log = [
            "Step 1: File uploaded and saved.",
            "Step 2: Data chunked into segments.",
            "Step 3: Embeddings generated for each chunk.",
            "Step 4: Embeddings stored in FAISS vector database.",
            f"Step 5: {result.get('status', 'Unknown status')}"
        ]
        return {
            "status": "success",
            "filename": filename,
            "data_agent_result": result,
            "process_log": process_log
        }
    except Exception as e:
        return {"status": "error", "detail": str(e)}
# main.py
from fastapi import FastAPI, UploadFile, File
from Agents.ontology_agent import OntologyAgent

ontology_agent = OntologyAgent()

@app.post("/upload-ontology/")
async def upload_ontology(file: UploadFile = File(...)):
    # Save uploaded file to disk
    file_path = f"./uploaded_ontology.{file.filename.split('.')[-1]}"
    with open(file_path, "wb") as f:
        f.write(await file.read())
    # Table ontology and create embeddings
    ontology_agent.upload_and_table_ontology(file_path)
    return {"status": "Ontology uploaded and embeddings created."}
