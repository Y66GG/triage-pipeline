from typing import Literal
from pydantic import BaseModel, Field

Category = Literal[
    "billing",
    "technical_issue",
    "account_access",
    "complaint",
    "product_question",
    "feature_request",
    "shipping_delivery",
    "spam_or_abuse",
    "out_of_scope",
    "unclassified",
]

Priority = Literal["P0", "P1", "P2", "P3"]


class TriageDecision(BaseModel):
    category: Category = Field(..., description="Best-fit category for the message")
    priority: Priority = Field(..., description="P0 = urgent/business-critical, P3 = low priority")
    summary: str = Field(..., max_length=280, description="Neutral one-sentence summary. Only facts present in the message.")
    suggested_action: str = Field(..., max_length=280, description="Concrete next step for a support agent or system")
    needs_human: bool = Field(..., description="True if a human should review before acting")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Model's own confidence in this decision")


TRIAGE_SCHEMA_JSON = TriageDecision.model_json_schema()
