import requests
import uvicorn
import re
import emoji
import logging
import time
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from textblob import TextBlob
from typing import List

# ------------------------------------------------------------------------------
# 1. COLORFUL LOGGING SETUP 
# ------------------------------------------------------------------------------
class CustomFormatter(logging.Formatter):
    cyan = "\x1b[36;20m"
    green = "\x1b[32;20m"
    yellow = "\x1b[33;20m"
    red = "\x1b[31;20m"
    reset = "\x1b[0m"
    format_str = "%(asctime)s | %(levelname)s | %(message)s"

    FORMATS = {
        logging.DEBUG: cyan + format_str + reset,
        logging.INFO: green + format_str + reset,
        logging.WARNING: yellow + format_str + reset,
        logging.ERROR: red + format_str + reset,
        logging.CRITICAL: red + "\x1b[1m" + format_str + reset
    }

    def format(self, record):
        log_fmt = self.FORMATS.get(record.levelno)
        formatter = logging.Formatter(log_fmt, datefmt='%H:%M:%S')
        return formatter.format(record)

logger = logging.getLogger("SentimindCore")
logger.setLevel(logging.INFO)
ch = logging.StreamHandler()
ch.setFormatter(CustomFormatter())
logger.addHandler(ch)

# ------------------------------------------------------------------------------
# 2. FASTAPI CONFIGURATION
# ------------------------------------------------------------------------------
app = FastAPI(
    title="Sentimind Neural Engine",
    description="Advanced Sentiment Analysis with Firebase Hybrid Logic",
    version="4.5.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ------------------------------------------------------------------------------
# 3. SECURITY & API SETTINGS
# ------------------------------------------------------------------------------
APIFY_TOKEN = "apify_api_fw7dSoafBkPyH5ZE5j85amFT7I1xxv22BY6h"

# ------------------------------------------------------------------------------
# 4. EMOJI SENTIMENT LEXICON
# ------------------------------------------------------------------------------
EMOJI_LEXICON = {
    "🔥": 0.85, "😍": 0.95, "🙌": 0.80, "👏": 0.75, "🚀": 0.90, 
    "✅": 0.70, "⭐": 0.85, "💯": 1.00, "👍": 0.75, "🎉": 0.85, 
    "🤩": 0.95, "👑": 0.90, "😂": 0.50, "✨": 0.60, "🧿": 0.40, 
    "💪": 0.80, "😎": 0.70, "🤝": 0.70, "😊": 0.90, "😋": 0.95,
    "❤️": 0.95, "🥰": 0.95, "😡": -0.90, "🤮": -0.95, "👎": -0.85, 
    "💩": -1.00, "❌": -0.80, "💔": -0.90, "🤡": -0.70, "🤔": -0.10
}

# ------------------------------------------------------------------------------
# 5. DATA SCHEMAS
# ------------------------------------------------------------------------------
class ScanRequest(BaseModel):
    url: str

class TextRequest(BaseModel):
    text: str

class AnalysisResult(BaseModel):
    text: str
    score: float
    label: str
    username: str

class BatchResponse(BaseModel):
    status: str
    total_scanned: int
    average_score: float
    results: List[AnalysisResult]

# ------------------------------------------------------------------------------
# 6. CORE LOGIC FUNCTIONS
# ------------------------------------------------------------------------------
def preprocess_text(text: str) -> str:
    demojized = emoji.demojize(text)
    clean = demojized.replace(':', ' ').replace('_', ' ').replace('-', ' ')
    return " ".join(clean.split())

def calculate_hybrid_score(raw_text: str) -> float:
    processed = preprocess_text(raw_text)
    nlp_analysis = TextBlob(processed)
    text_polarity = nlp_analysis.sentiment.polarity
    clean_raw_text = raw_text.replace('\ufe0f', '') 
    
    emoji_score_sum = 0
    emoji_count = 0
    for char in clean_raw_text:
        if char in EMOJI_LEXICON:
            emoji_score_sum += EMOJI_LEXICON[char]
            emoji_count += 1
            
    if emoji_count > 0:
        avg_emoji_score = emoji_score_sum / emoji_count
        final_score = (text_polarity * 0.5) + (avg_emoji_score * 0.5) if abs(text_polarity) > 0.1 else avg_emoji_score
    else:
        final_score = text_polarity

    return max(-1.0, min(1.0, round(final_score, 2)))

# ------------------------------------------------------------------------------
# 7. API ENDPOINTS
# ------------------------------------------------------------------------------
@app.get("/")
async def health_check():
    return {"status": "online", "engine": "Sentimind Neural v4.5"}

@app.post("/analyze")
async def analyze_single_text(req: TextRequest):
    try:
        score = calculate_hybrid_score(req.text)
        final_val = score * 10
        logger.info(f"🧠 Evaluated Input: '{req.text}' | Score: {final_val}")
        return {
            "text": req.text,
            "score": round(final_val, 1),
            "label": "Positive" if final_val >= 1.5 else "Negative" if final_val <= -1.5 else "Neutral"
        }
    except Exception as e:
        logger.error(f"Analysis Error: {e}")
        raise HTTPException(status_code=500, detail="Neural core processing failed.")

@app.post("/scan-instagram", response_model=BatchResponse)
async def scan_instagram(req: ScanRequest):
    start_time = time.time()
    
    if not req.url.startswith("https://www.instagram.com/"):
        logger.warning(f"❌ Invalid URL format detected.")
        raise HTTPException(status_code=400, detail="Invalid Instagram URL format.")

    logger.info(f"📡 Sending Secure Request to Apify Cloud for: {req.url}")

    # Correct Endpoint with -items suffix
    api_url = f"https://api.apify.com/v2/acts/apify~instagram-comment-scraper/run-sync-get-dataset-items?token={APIFY_TOKEN}"

    payload = {
        "directUrls": [req.url],
        "resultsLimit": 25
    }

    try:
        # Proper spacing inside try-block
        response = requests.post(api_url, json=payload, timeout=60)
        response.raise_for_status()
        items = response.json()

        if not items:
            logger.warning("⚠️ No comments found by Apify.")
            return {"status": "empty", "total_scanned": 0, "average_score": 0, "results": []}

        processed_results = []
        total_polarity = 0
        
        for item in items:
            raw_text = item.get('text', '')
            if not raw_text: continue
            
            polarity = calculate_hybrid_score(raw_text)
            score_final = round(polarity * 10, 1)
            total_polarity += score_final
            
            uname = item.get('ownerUsername') or item.get('username') or 'User'

            processed_results.append({
                "text": raw_text,
                "score": score_final,
                "label": "Positive" if score_final >= 1.5 else "Negative" if score_final <= -1.5 else "Neutral",
                "username": uname
            })

        avg_score = round(total_polarity / len(processed_results), 2) if processed_results else 0
        logger.info(f"✅ Apify Synced {len(processed_results)} comments in {round(time.time() - start_time, 2)}s")
        
        return {
            "status": "success",
            "total_scanned": len(processed_results),
            "average_score": avg_score,
            "results": processed_results
        }

    except requests.exceptions.RequestException as e:
        logger.error(f"Apify Network Error: {e}")
        return {"status": "error", "total_scanned": 0, "average_score": 0, "results": []}

# ------------------------------------------------------------------------------
# 8. SERVER STARTUP (Must ALWAYS be at the very bottom!)
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    print("\033[96m" + "="*60 + "\033[0m")
    print("\033[1;95m   🚀 SENTIMIND NEURAL ENGINE v4.5 \033[0m")
    print("\033[90m      Developed by HVPM Students \033[0m")
    print("\033[96m" + "="*60 + "\033[0m")
    
    uvicorn.run(app, host="0.0.0.0", port=8000, log_config=None)