from enum import Enum
from pydantic import BaseModel

class RouteType(str, Enum):
    DIRECT = "DIRECT"
    DOCUMENT = "DOCUMENT"

class RouteDecision(BaseModel):
    route: RouteType
    confidence: float
    reason: str
