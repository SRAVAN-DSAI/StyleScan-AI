from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import uvicorn
import os
import io
import base64
import time
import numpy as np
import xgboost as xgb
from PIL import Image
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from app.agents.rag_agent import StyleAgent
from duckduckgo_search import DDGS
import re
import json
import traceback

app = FastAPI(title="StyleScan AI API (Final Polish)")

# --- Config ---
QDRANT_HOST = os.getenv("QDRANT_HOST", "qdrant") # Docker hostname
QDRANT_PORT = 6333
MODEL_PATH = "data/valuation_model.json"
ENCODER_PATH = "data/brand_map.json"

# Global State
clip_model = None
xgb_model = None
qdrant_client = None
agent = None
brand_map = None
global_mean_price = 0

@app.on_event("startup")
async def startup_event():
    global clip_model, xgb_model, qdrant_client, agent, brand_map, global_mean_price
    print("🧠 Loading CLIP...")
    clip_model = SentenceTransformer('clip-ViT-B-32')
    
    print("📈 Loading XGBoost...")
    xgb_model = xgb.XGBRegressor()
    if os.path.exists(MODEL_PATH): xgb_model.load_model(MODEL_PATH)
    
    print("🏷️ Loading Brand Map...")
    if os.path.exists(ENCODER_PATH):
        try:
            with open(ENCODER_PATH, 'r') as f:
                data = json.load(f)
                brand_map = data.get("map", {})
                global_mean_price = data.get("global_mean", 6.0)
        except: pass
            
    print("🔌 Connecting Qdrant...")
    qdrant_client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    
    print("🤖 Initializing Agent...")
    try:
        agent = StyleAgent(model_name="llama3.2:1b")
    except:
        agent = None
        print("⚠️ Agent Offline")
        
    print("✅ System Ready.")

# --- Helpers ---
def encode_image_to_base64(path):
    if path and os.path.exists(path):
        try:
            with open(path, "rb") as img_file:
                return base64.b64encode(img_file.read()).decode('utf-8')
        except: return None
    return None

def search_live_price_inr(product_name, brand):
    # CLEANER SEARCH: Removed redundant "shoes footwear" to get more hits
    clean_name = product_name.replace("Men's", "").replace("Women's", "").strip()
    clean_brand = brand if brand != "Unknown" else ""
    
    # Query: "Puma Sneakers price india" (Simple & Effective)
    query = f"{clean_brand} {clean_name} price india"
    print(f"🔎 LIVE SEARCH: '{query}'")
    
    try:
        results = DDGS().text(query, region='in-en', timelimit='y', max_results=6)
        prices = []
        snippets = []
        price_pattern = r'(?:₹|Rs\.?|INR)\s?(\d{1,3}(?:,\d{2})*(?:,\d{3})*(?:\.\d{2})?)'
        
        for r in results:
            title = r.get('title', '')
            link = r.get('href', '')
            body = r.get('body', '')
            
            # Filter Cars/Junk
            if "ford" in title.lower() or "car" in title.lower(): continue
            if "pinterest" in link: continue

            found_prices = re.findall(price_pattern, title + " " + body)
            for p in found_prices:
                try:
                    val = float(p.replace(',', ''))
                    if 300 < val < 100000: prices.append(val)
                except: continue
            
            if len(snippets) < 3:
                snippets.append(f"- [{title}]({link})")

        if prices:
            avg = sum(prices) / len(prices)
            summary = f"Found {len(prices)} listings: ₹{min(prices):,.0f} - ₹{max(prices):,.0f}"
            return {"avg_price": avg, "summary": summary, "sources": snippets}
        else:
            return {"avg_price": None, "summary": "No exact matches found.", "sources": snippets}
    except:
        return {"avg_price": None, "summary": "Search Unavailable", "sources": []}

# --- Endpoints ---
class ValuationResponse(BaseModel):
    predicted_price: float
    confidence_score: float
    currency: str = "INR"
    evidence: List[dict]
    ai_analysis: str
    live_market_data: Optional[dict] = None
    latency_ms: float

class ChatRequest(BaseModel):
    user_query: str
    history: List[dict]
    context_summary: str 
    evidence: List[dict]

@app.post("/analyze", response_model=ValuationResponse)
async def analyze_image(file: UploadFile = File(...)):
    start_time = time.time()
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        embedding = clip_model.encode(image).tolist()

        # 1. Retrieval
        search_result = qdrant_client.search(collection_name="fashion_items", query_vector=embedding, limit=5)
        if not search_result: raise HTTPException(status_code=404, detail="No matches found.")

        # 2. Brand Inference
        top_match = search_result[0]
        inferred_brand = top_match.payload.get('brand', 'other').lower()
        top_match_name = top_match.payload.get("product_display_name", "")

        # 3. Prediction
        brand_val = global_mean_price
        if brand_map and inferred_brand in brand_map:
            brand_val = brand_map[inferred_brand]

        features = np.hstack((np.array([embedding]), np.array([[brand_val]])))
        predicted_log_price = float(xgb_model.predict(features)[0])
        predicted_price = float(np.expm1(predicted_log_price))
        avg_similarity = sum([hit.score for hit in search_result]) / len(search_result)

        # 4. Agent Analysis
        ai_report = "Agent Offline"
        if agent:
            prompt_override = (
                f"Analyze this item valued at ₹{predicted_price:.0f}. "
                "CRITICAL RULE: DO NOT use '$' or 'USD'. Use ONLY '₹' or 'Rupees'. "
                f"It is similar to {top_match_name} by {inferred_brand}."
            )
            ai_report = agent.chat(prompt_override, [])

        evidence_list = []
        for i, hit in enumerate(search_result):
            p = hit.payload
            img_b64 = encode_image_to_base64(p.get('image_path', ''))
            evidence_list.append({
                "name": p.get("product_display_name", "Unknown"),
                "price": p.get("price", 0.0),
                "brand": p.get("brand", "Unknown"),
                "year": 2024,
                "usage": "Myntra Data",
                "similarity": hit.score,
                "image_data": img_b64
            })

        live_data = None
        if top_match_name: 
            live_data = search_live_price_inr(top_match_name, inferred_brand)

        latency = round((time.time() - start_time) * 1000, 2)

        return ValuationResponse(
            predicted_price=round(predicted_price, 2),
            confidence_score=round(avg_similarity, 2),
            evidence=evidence_list,
            ai_analysis=ai_report,
            live_market_data=live_data,
            latency_ms=latency
        )
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/chat")
async def chat_endpoint(request: ChatRequest):
    try:
        evidence_context = "--- INDIA MARKET DATA ---\n"
        for i, item in enumerate(request.evidence):
            evidence_context += (
                f"[ITEM #{i+1}] Name: {item['name']} | Price: ₹{item['price']:.0f} | Brand: {item.get('brand', 'Unknown')}\n"
            )
        
        # IMPROVED SYSTEM PROMPT: Professional Tone
        system_instruction = (
            "ROLE: You are an Expert Indian Fashion Analyst.\n"
            "LANGUAGE: English ONLY.\n"
            "CURRENCY: Use ONLY Indian Rupees (₹).\n"
            "TASK: Explain price differences based on Brand Equity and Material.\n"
            "TONE: Professional and Objective. Do NOT accuse brands of being 'fake' unless explicitly stated.\n"
            "LOGIC: Explain that budget brands (like Yuuki) use affordable materials, while premium brands (Puma) charge for technology and brand value.\n"
        )
        
        full_context = f"{system_instruction}\n{evidence_context}\n\nSUMMARY: {request.context_summary}"
        prompt = f"CONTEXT:\n{full_context}\n\nUSER QUERY:\n{request.user_query}"
        
        if agent:
            response_text = agent.chat(user_query=prompt, conversation_history=request.history)
        else:
            response_text = "Agent Offline."
            
        return {"reply": response_text}
    except Exception as e:
         raise HTTPException(status_code=500, detail=str(e))

@app.get("/metrics")
def get_model_metrics():
    path = "data/model_metrics.json"
    if os.path.exists(path):
        import json
        with open(path, "r") as f: return json.load(f)
    return {}