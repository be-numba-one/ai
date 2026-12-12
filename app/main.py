import os
import logging
from contextlib import asynccontextmanager
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Depends, Security, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.security.api_key import APIKeyHeader
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse

from app.schemas import (
    ChatRequest, ChatResponse,
    PredictTimeRequest, PredictTimeResponse,
    NotificationRequest, NotificationResponse
)
from app.services.rag_service import index_knowledge_base, generate_rag_reply
from app.services.ml_service import predict_intent, predict_completion_hours
from app.services.notif_service import generate_pickup_notification
from app.services.guardrail_service import evaluate_guardrail

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    index_knowledge_base()
    yield


tags_metadata = [
    {"name": "System", "description": "Pengecekan status dan kesiapan server AI."},
    {"name": "Chatbot & Intent", "description": "Klasifikasi 8 intent pelanggan dan jawaban RAG berbasis data/kb.json."},
    {"name": "Prediksi & Notifikasi", "description": "Estimasi durasi pengerjaan cucian dan draf notifikasi WhatsApp."},
]

app = FastAPI(
    title="Cinta Laundry AI Service",
    description=(
        "REST API layanan AI untuk UMKM **Cinta Laundry** mencakup klasifikasi 8 intent pelanggan, "
        "chatbot RAG berbasis `data/kb.json`, prediksi durasi pengerjaan cucian, dan generator notifikasi WhatsApp.\n\n"
        "**Cara mencoba di Swagger UI:** Klik tombol **Authorize** di kanan atas, masukkan nilai `SERVICE_API_KEY` pada header `X-API-Key`, lalu pilih endpoint yang ingin diuji."
    ),
    version="1.2.0",
    openapi_tags=tags_metadata,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={
            "detail": "Input tidak valid. Pastikan seluruh kolom wajib terisi sesuai format (pesan tidak kosong dan maksimal 500 karakter).",
            "errors": jsonable_encoder(exc.errors()),
        },
    )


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

# 2. Autentikasi & RBAC Service Account via X-API-Key
API_KEY_NAME = "X-API-Key"
api_key_header = APIKeyHeader(name=API_KEY_NAME, auto_error=False)


def get_service_account_role(api_key: str = Security(api_key_header)) -> str:
    core_key = os.getenv("SERVICE_API_KEY")
    readonly_key = os.getenv("READONLY_API_KEY")

    if not core_key:
        logger.error("SERVICE_API_KEY belum dikonfigurasi; menolak request")
        raise HTTPException(status_code=503, detail="Layanan belum dikonfigurasi.")

    if not api_key:
        raise HTTPException(status_code=401, detail="Unauthorized: Invalid or missing X-API-Key")

    if api_key == core_key:
        return "backend_core"
    if readonly_key and api_key == readonly_key:
        return "internal_readonly"

    raise HTTPException(status_code=401, detail="Unauthorized: Invalid or missing X-API-Key")


def require_backend_core(role: str = Depends(get_service_account_role)) -> str:
    if role != "backend_core":
        raise HTTPException(
            status_code=403,
            detail="Forbidden: Service account role 'internal_readonly' tidak memiliki izin mengakses endpoint ini."
        )
    return role


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")


@app.get("/health", tags=["System"], summary="Cek kesehatan server")
def health_check():
    return {"status": "ok", "service": "cinta-laundry-ai"}


@app.post(
    "/chat",
    response_model=ChatResponse,
    dependencies=[Depends(require_backend_core)],
    tags=["Chatbot & Intent"],
    summary="Klasifikasi intent & balas pesan pelanggan via RAG",
    responses={
        401: {"description": "Header X-API-Key kosong atau tidak valid"},
        403: {"description": "Role service account tidak memiliki izin"},
        422: {"description": "Input pesan kosong atau melebihi 500 karakter"},
        503: {"description": "SERVICE_API_KEY belum dikonfigurasi di server"},
    },
)
def chat_endpoint(payload: ChatRequest):
    try:
        is_allowed, sanitized_message, rejection_reply = evaluate_guardrail(payload.message)
        if not is_allowed:
            return ChatResponse(
                intent="out_of_scope",
                confidence=1.0,
                action="reject_out_of_scope",
                answer=rejection_reply,
            )

        intent, confidence = predict_intent(sanitized_message)
        answer, action = generate_rag_reply(sanitized_message, intent, confidence)
        return ChatResponse(
            intent=intent,
            confidence=confidence,
            action=action,
            answer=answer
        )
    except Exception:
        logger.exception("Error saat memproses /chat")
        raise HTTPException(status_code=500, detail="Terjadi kesalahan internal pada layanan chat AI.")


@app.post(
    "/predict-time",
    response_model=PredictTimeResponse,
    dependencies=[Depends(require_backend_core)],
    tags=["Prediksi & Notifikasi"],
    summary="Prediksi estimasi waktu selesai cucian",
    responses={
        401: {"description": "Header X-API-Key kosong atau tidak valid"},
        403: {"description": "Role service account tidak memiliki izin"},
        422: {"description": "Input layanan atau angka berat/antrean tidak valid"},
        503: {"description": "SERVICE_API_KEY belum dikonfigurasi di server"},
    },
)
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


@app.post(
    "/generate-notification",
    response_model=NotificationResponse,
    dependencies=[Depends(require_backend_core)],
    tags=["Prediksi & Notifikasi"],
    summary="Buat draf pesan WhatsApp notifikasi cucian selesai",
    responses={
        401: {"description": "Header X-API-Key kosong atau tidak valid"},
        403: {"description": "Role service account tidak memiliki izin"},
        422: {"description": "Data pesanan tidak lengkap atau tipe data salah"},
        503: {"description": "SERVICE_API_KEY belum dikonfigurasi di server"},
    },
)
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