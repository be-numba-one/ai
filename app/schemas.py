from pydantic import BaseModel, Field
from typing import Literal, Optional

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="Pesan dari pelanggan")
    session_id: Optional[str] = Field(default=None, description="ID sesi percakapan")

class ChatResponse(BaseModel):
    intent: str
    confidence: float
    action: Literal["answer", "open_order_form", "escalate_admin"]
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
    estimated_time: Optional[str] = None

class NotificationResponse(BaseModel):
    message: str