from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

from app.schemas import (
    ChatRequest, ChatResponse,
    PredictTimeRequest, PredictTimeResponse,
    NotificationRequest, NotificationResponse
)
from app.services.ml_service import predict_intent, predict_completion_hours
from app.services.rag_service import index_knowledge_base, generate_rag_reply
from app.services.notif_service import generate_pickup_notification

load_dotenv()

@asynccontextmanager
async def lifespan(app: FastAPI):
    index_knowledge_base()
    yield

app = FastAPI(
    title="Cinta Laundry AI Service",
    description="REST API untuk Chatbot FAQ (RAG), Prediksi Waktu Laundry, dan GenAI Notification",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")

@app.get("/health")
def health_check():
    return {"status": "ok", "service": "cinta-laundry-ai"}

@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(payload: ChatRequest):
    try:
        classification = predict_intent(payload.message)
        intent = classification["intent"]
        confidence = classification["confidence"]

        answer, action = generate_rag_reply(payload.message, intent, confidence)

        return ChatResponse(
            intent=intent,
            confidence=confidence,
            action=action,
            answer=answer
        )
    except Exception as e:
        raise HTTPException(
            status_code=503,
            detail={"code": "AI_UNAVAILABLE", "message": f"Layanan AI sedang sibuk: {str(e)}"}
        )

@app.post("/predict-time", response_model=PredictTimeResponse)
def predict_time_endpoint(payload: PredictTimeRequest):
    hours = predict_completion_hours(
        service=payload.service,
        weight_kg=payload.weight_kg,
        same_day=payload.same_day,
        active_orders=payload.active_orders_count
    )
    label = f"Estimasi selesai sekitar {hours} jam" if hours < 24 else f"Estimasi selesai sekitar {round(hours/24, 1)} hari"
    return PredictTimeResponse(estimated_hours=hours, estimated_label=label)

@app.post("/generate-notification", response_model=NotificationResponse)
def notification_endpoint(payload: NotificationRequest):
    try:
        msg = generate_pickup_notification(
            customer_name=payload.customer_name,
            order_id=payload.order_id,
            service=payload.service,
            total_price=payload.total_price
        )
        return NotificationResponse(notification_message=msg)
    except Exception as e:
        raise HTTPException(
            status_code=503,
            detail={"code": "AI_UNAVAILABLE", "message": f"Gagal membuat notifikasi: {str(e)}"}
        )