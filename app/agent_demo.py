# import os
# from typing import TypedDict, List
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.messages import AIMessage
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langgraph.graph import MessagesState, StateGraph, END

# Load Env
load_dotenv()

# --- 1. CONFIGURATION ---
ROUTER_MODEL_ID = "llama-3.1-8b-instant"
MEDICAL_MODEL_ID = "llama-3.3-70b-versatile"

# --- 2. SETUP MODELS ---
# Router (Fast)
router_llm = ChatGroq(temperature=0, model_name=ROUTER_MODEL_ID)

# Medical Expert (Smart)
medical_llm = ChatGroq(temperature=0.3, model_name=MEDICAL_MODEL_ID)

# Setup Embeddings (CPU - uses your local RAM)
# This matches your FAISS index
embeddings = HuggingFaceEmbeddings(model_name="abhinand/MedEmbed-base-v0.1")

# Load Vector Store
try:
    vector_store = FAISS.load_local(
        "vectorstore", 
        embeddings, 
        allow_dangerous_deserialization=True
    )
    retriever = vector_store.as_retriever(search_kwargs={"k": 3}) # Get top 3 chunks
    print("✅ RAG System Online: Medical Encyclopedia Loaded.")
except Exception as e:
    print(f"⚠️ RAG Offline: {e}. Using dummy knowledge.")
    retriever = None

# --- 3. DEFINE STATE ---
class AgentState(MessagesState):
    user_id: str
    intent: str
    final_response: str

# --- 4. DEFINE NODES ---

def router_node(state: AgentState):
    """
    Uses Llama-3-8B to classify intent quickly.
    """
    last_msg = state["messages"][-1].content
    
    print(f"--- 🚦 Routing Message: '{last_msg}' ---")
    
    prompt = PromptTemplate(
        template="""<|begin_of_text|>
        You are the Triage Router for Lagos Health Clinic.
        
        Classify the user input into exactly one category:
        - "medical": Symptoms, pain, health questions, side effects.
        - "faq": Hours, location, pricing, parking, general info.
        
        Return ONLY JSON: {{ "intent": "medical" }} or {{ "intent": "faq" }}
        
        User Input: {input}
        """,
        input_variables=["input"]
    )
    
    chain = prompt | router_llm | JsonOutputParser()
    try:
        res = chain.invoke({"input": last_msg})
        intent = res.get("intent", "faq")
    except:
        # Fallback if parsing fails
        intent = "faq"
        
    return {"intent": intent}

def faq_node(state: AgentState):
    """
    Uses Llama-3-8B for simple questions.
    """
    last_msg = state["messages"][-1].content
    
    template = """You are the reception assistant for Lagos Health Clinic.
    
    KEY INFO:
    - Hours: 8am - 8pm, Mon-Sat.
    - Location: 123 Victoria Island, Lagos.
    - Services: General Practice, Pediatrics, Labs.
    
    User Question: {question}
    
    Answer politely and briefly:"""
    
    chain = PromptTemplate.from_template(template) | router_llm | StrOutputParser()
    response = chain.invoke({"question": last_msg})
    
    return {
        "messages": [AIMessage(content=response)],
        "final_response": response
        }

def medical_node(state: AgentState):
    """
    Uses Llama-3-70B (The 'Professor') + RAG for medical advice.
    """
    last_msg = state["messages"][-1].content
    
    # 1. Retrieve Context from FAISS
    context = ""
    if retriever:
        try:
            docs = retriever.invoke(last_msg)
            context = "\n\n".join([d.page_content for d in docs])
            print(f"📚 Retrieved {len(docs)} medical chunks.")
        except Exception as e:
            print(f"RAG Error: {e}")
            context = "Standard Protocol: Advise patient to see a doctor."
    
    # 2. The 'Med42' Persona Prompt
    template = """<|begin_of_text|><|start_header_id|>system<|end_header_id|>
    You are Med42, an expert Clinical AI Assistant.
    
    GUIDELINES:
    1. Use the MEDICAL CONTEXT below to answer.
    2. TRIAGE RISKS:
       - If High Risk (Chest pain, Diff breathing): Start with "URGENT: Go to ER immediately."
       - If Medium Risk: Recommend booking an appointment.
       - If Low Risk: Provide self-care advice.
    3. Be empathetic but professional. 
    4. Keep answers concise (max 3-4 sentences).
    
    MEDICAL CONTEXT:
    {context}
    <|eot_id|><|start_header_id|>user<|end_header_id|>
    Patient Symptoms: {question}
    <|eot_id|><|start_header_id|>assistant<|end_header_id|>
    """
    
    chain = PromptTemplate.from_template(template) | medical_llm | StrOutputParser()
    response = chain.invoke({"context": context, "question": last_msg})
    
    return {
        "messages": [AIMessage(content=response)],
        "final_response": response
        }

# --- 5. BUILD GRAPH ---
workflow = StateGraph(AgentState)

# Add nodes
workflow.add_node("router", router_node)
workflow.add_node("faq", faq_node)
workflow.add_node("medical", medical_node)

# Set entry
workflow.set_entry_point("router")

# Define edges
def decide_next(state):
    return state["intent"]

workflow.add_conditional_edges(
    "router",
    decide_next,
    {
        "medical": "medical",
        "faq": "faq"
    }
)

workflow.add_edge("medical", END)
workflow.add_edge("faq", END)

app_graph = workflow.compile()