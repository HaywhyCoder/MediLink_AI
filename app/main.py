from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
from app.services.memory_service import db
from app.agent_demo import app_graph
from langchain_core.messages import HumanMessage

app = FastAPI(title="MediLink Health Agent Demo")

class ConnectRequest(BaseModel):
    user_id: Optional[str] = None 

class ChatRequest(BaseModel):
    user_id: str
    message: str = None  # Optional, because first call might just be to "connect"

@app.post("/connect")
async def connect_user(payload: ConnectRequest):
    """
    If payload.user_id is None -> New User (Generate UUID).
    If payload.user_id exists -> Returning User (Welcome Back).
    """
    user_id = payload.user_id
    user = None

    if user_id:
        user = db.get_user(user_id)
    
    if not user:
        # Generate new User ID using our updated DB logic
        new_id, user_data = db.create_user(name="Guest")
        
        return {
            "response": "Hello! I am your AI Health Assistant. I can help with symptoms or general clinic info. What is your name?",
            "user_id": new_id, # <--- Frontend must save this!
            "status": "onboarding"
        }
    else:
        # Returning User
        history = db.get_history(user_id)
        last_topic = "previous conversation" if history else "health"
            
        return {
            "response": f"Welcome back {user.get('name', 'Guest')}! How can I help with your {last_topic} today?",
            "user_id": user_id,
            "status": "active"
        }

@app.post("/chat")
async def chat(payload: ChatRequest):
    if not payload.message:
        raise HTTPException(status_code=400, detail="Message required")

    # 1. Save User Message
    db.add_message(payload.user_id, "user", payload.message)
    
    # 2. Check if we should update their name (simple hack for demo)
    # If the user status is 'new', assume the first message is their name
    user = db.get_user(payload.user_id)
    if user and user["status"] == "new":
        db.update_user_data(payload.user_id, {"name": payload.message, "status": "active"})

    # 3. Retrieve History (Last 5 messages for context)
    # We pass this to the graph if we want conversation memory
    history = db.get_history(payload.user_id)[-5:]
    
    # 4. Run Groq Agent
    inputs = {
        "messages": [HumanMessage(content=payload.message)],
        "user_id": payload.user_id,
        "intent": "",
        "final_response": ""
    }
    
    result = await app_graph.ainvoke(inputs)
    ai_response = result["final_response"]
    
    # 5. Save AI Response
    db.add_message(payload.user_id, "ai", ai_response)
    
    return {
        "response": ai_response,
        "intent": result["intent"]
    }

# Run with: uvicorn app.main:app --reload