from typing import Literal, Optional
from pydantic import BaseModel, Field

IntentLabel = Literal[
    "pemesanan",
    "status_pesanan",
    "harga",
    "layanan",
    "jam_operasional",
    "lokasi",
    "komplain",
    "sapaan_umum",
]

ActionLabel = Literal["answer", "open_order_form", "escalate_admin"]

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=500)


class ChatResponse(BaseModel):
    intent: Literal[
        "pemesanan",
        "status_pesanan",
        "harga",
        "layanan",
        "jam_operasional",
        "lokasi",
        "komplain",
        "sapaan_umum",
        "out_of_scope",
    ]
    confidence: float
    action: Literal[
        "answer",
        "open_order_form",
        "escalate_admin",
        "reject_out_of_scope",
    ]
    answer: str

class PredictTimeRequest(BaseModel):
    service: str
    weight_kg: float = Field(..., gt=0)
    same_day: bool = False
    active_orders_count: int = Field(default=1, ge=0)

class PredictTimeResponse(BaseModel):
    estimated_hours: float
    estimated_label: str

class NotificationRequest(BaseModel):
    customer_name: str
    order_id: str
    service: str
    status: str
    total_price: Optional[int] = Field(default=None, ge=0)

class NotificationResponse(BaseModel):
    message: str