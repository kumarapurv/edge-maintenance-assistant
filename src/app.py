import streamlit as st
import os
import chromadb
import time
from llama_cpp import Llama
from llama_cpp.llama_chat_format import Llava15ChatHandler

# --- CONFIGURATION ---
st.set_page_config(page_title="Edge Maintenance Assistant", layout="wide")
MODEL_PATH = "./models/ggml-model-q4_k.gguf"
CLIP_PATH = "./models/mmproj-model-f16.gguf"
DB_PATH = "data/vector_db"

# --- SYSTEM INIT (Cached) ---
@st.cache_resource
def load_ai_system():
    """
    Loads the models only ONCE. 
    This prevents memory spikes and reloading delays.
    """
    print("--- LOADING EDGE AI SYSTEM ---")
    
    # 1. Load Vision Model (The Eye)
    chat_handler = Llava15ChatHandler(clip_model_path=CLIP_PATH)
    llm = Llama(
        model_path=MODEL_PATH,
        chat_handler=chat_handler,
        n_ctx=2048,
        n_gpu_layers=-1, # Metal Acceleration
        verbose=False
    )
    
    # 2. Connect to Vector DB (The Memory)
    client = chromadb.PersistentClient(path=DB_PATH)
    # Note: We rely on Chroma's default embedding function which matches our ingest
    collection = client.get_collection("manual_pages")
    
    return llm, collection

# --- UI LAYOUT ---
st.title("🛠️ Edge-Native Maintenance Assistant")
st.markdown("**Status:** 🟢 System Online | **Mode:** Offline (Air-Gapped)")

# Load models immediately
with st.spinner("Booting Neural Engines..."):
    llm, collection = load_ai_system()

# Split screen: Camera/Input on Left, Analysis on Right
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("1. Visual Input")
    uploaded_file = st.file_uploader("Upload an image of the machine part", type=["jpg", "png", "jpeg"])
    
    if uploaded_file:
        # Save temp file for the C++ binding to read
        temp_path = "temp_query_image.jpg"
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        st.image(uploaded_file, caption="Technician View", use_container_width=True)
        
        if st.button("Analyze Component", type="primary"):
            with st.spinner("Identifying part and retrieving manual..."):
                
                # --- STEP 1: VISION INFERENCE ---
                # We ask the VLM to describe it specifically for search
                prompt = "Describe this component in technical detail. Identify the specific part name if possible. Be concise."
                
                t0 = time.time()
                response = llm.create_chat_completion(
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {"type": "image_url", "image_url": {"url": f"file://{os.path.abspath(temp_path)}"}}
                            ]
                        }
                    ],
                    max_tokens=150,
                    temperature=0.1
                )
                t1 = time.time()
                vision_time = t1 - t0
                
                vision_description = response["choices"][0]["message"]["content"]
                
                # --- STEP 2: RAG RETRIEVAL ---
                t2 = time.time()
                # Use the vision description to query the database
                results = collection.query(
                    query_texts=[vision_description],
                    n_results=1
                )
                t3 = time.time()
                rag_time = t3 - t2
                
                # Store results in session state to display on the right
                st.session_state['vision_result'] = vision_description
                st.session_state['manual_result'] = results
                # Store latency metrics in session state
                st.session_state['metrics'] = {
                    "vision": f"{vision_time:.2f}s",
                    "rag": f"{rag_time:.4f}s"
                }

with col2:
    st.subheader("2. AI Diagnosis & Retrieval")
    
    if 'vision_result' in st.session_state:
        # ----- Metrics Display ------
        m_col1, m_col2 = st.columns(2)
        m_col1.metric("👁️ Vision Latency", st.session_state['metrics']['vision'])
        m_col2.metric("🧠 Search Latency", st.session_state['metrics']['rag'])
        st.divider()
        # ----------------------------
        
        st.success("✅ Visual Identification")
        st.write(st.session_state['vision_result'])
        
        st.divider()
        
        st.info("📖 Relevant Manual Page")
        # Extract metadata and text
        top_match = st.session_state['manual_result']
        page_num = top_match['metadatas'][0][0]['page']
        content = top_match['documents'][0][0]
        
        st.markdown(f"**Source:** Voron Manual | **Page:** {page_num}")
        st.text_area("Content Preview", content, height=300)
        
    else:
        st.info("Waiting for input...")
