import os
import logging
from contextlib import asynccontextmanager
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Depends, Security
from fastapi.security.api_key import APIKeyHeader
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

from app.schemas import (
    ChatRequest, ChatResponse,
    PredictTimeRequest, PredictTimeResponse,
    NotificationRequest, NotificationResponse
)
from app.services.rag_service import index_knowledge_base, generate_rag_reply
from app.services.ml_service import predict_intent, predict_completion_hours
from app.services.notif_service import generate_pickup_notification

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    index_knowledge_base()
    yield


app = FastAPI(title="Cinta Laundry AI Service", version="1.1.0", lifespan=lifespan)

# 1. Batasi CORS berdasarkan environment variable
raw_origins = os.getenv("ALLOWED_ORIGINS", "http://localhost:3000,http://localhost:5173,http://localhost:5000")
allowed_origins = [origin.strip() for origin in raw_origins.split(",") if origin.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# 2. Autentikasi X-API-Key untuk endpoint AI
API_KEY_NAME = "X-API-Key"
api_key_header = APIKeyHeader(name=API_KEY_NAME, auto_error=False)

def verify_api_key(api_key: str = Security(api_key_header)):
    expected_key = os.getenv("SERVICE_API_KEY")
    if not expected_key:
        logger.error("SERVICE_API_KEY belum dikonfigurasi; menolak request")
        raise HTTPException(status_code=503, detail="Layanan belum dikonfigurasi.")
    if api_key != expected_key:
        raise HTTPException(status_code=401, detail="Unauthorized: Invalid or missing X-API-Key")
    return api_key

@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")

@app.get("/health")
def health_check():
    return {"status": "ok", "service": "cinta-laundry-ai"}

@app.post("/chat", response_model=ChatResponse, dependencies=[Depends(verify_api_key)])
def chat_endpoint(payload: ChatRequest):
    try:
        intent, confidence = predict_intent(payload.message)
        answer, action = generate_rag_reply(payload.message, intent, confidence)
        return ChatResponse(
            intent=intent,
            confidence=confidence,
            action=action,
            answer=answer
        )
    except Exception:
        logger.exception("Error saat memproses /chat")
        raise HTTPException(status_code=500, detail="Terjadi kesalahan internal pada layanan chat AI.")

@app.post("/predict-time", response_model=PredictTimeResponse, dependencies=[Depends(verify_api_key)])
def predict_time_endpoint(payload: PredictTimeRequest):
    try:
        hours = predict_completion_hours(
            service=payload.service,
            weight_kg=payload.weight_kg,
            same_day=payload.same_day,
            active_orders=payload.active_orders_count
        )
        label = f"Estimasi selesai sekitar {hours} jam" if hours < 24 else f"Estimasi selesai sekitar {round(hours/24, 1)} hari"
        return PredictTimeResponse(estimated_hours=hours, estimated_label=label)
    except Exception:
        logger.exception("Error saat memproses /predict-time")
        raise HTTPException(status_code=500, detail="Terjadi kesalahan internal pada layanan prediksi waktu.")

@app.post("/generate-notification", response_model=NotificationResponse, dependencies=[Depends(verify_api_key)])
def generate_notification_endpoint(payload: NotificationRequest):
    try:
        msg = generate_pickup_notification(
            customer_name=payload.customer_name,
            order_id=payload.order_id,
            service=payload.service,
            total_price=payload.total_price
        )
        return NotificationResponse(message=msg)
    except Exception:
        logger.exception("Error saat memproses /generate-notification")
        raise HTTPException(status_code=500, detail="Terjadi kesalahan internal pada layanan notifikasi AI.")