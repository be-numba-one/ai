from typing import Literal
from pydantic import BaseModel, Field

# 1. Skema Endpoint chat (Sesuai docs/api-contract.md)
class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=500, description="Pesan dari pelanggan")
    
class ChatResponse(BaseModel):
    intent: str
    confidence: float
    action: Literal["answer", "open_order_foirm", "escalate_admin",]
    answer: str
    
# 2. Skema Main Quest: Prediksi Waktu Selesai (Random Forest)
class PredictTimeRequest(BaseModel):
    service: str
    weight_kg: float = Field(..., gt=0)
    same_day: bool = False
    active_orders_count: int = Field(default=1, ge=0)

class PredictTimeResponse(BaseModel):
    estimated_hours: float
    estimated_label: str
    
# 3. Skema Main Quest: Generative AI Notification
class NotificationRequest(BaseModel):
    customer_name: str
    order_id: str
    service: str
    total_price: int | None = None
    
class NotificationResponse(BaseModel):
    notification_message: str