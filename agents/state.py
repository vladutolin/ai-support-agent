from typing import TypedDict, Literal, Optional


class AgentState(TypedDict):
    user_query: str
    query_type: Optional[Literal["question", "escalation"]]
    retrieved_context: Optional[str]
    retrieved_sources: Optional[list[dict]]
    answer: Optional[str]
    confident: Optional[bool]
    escalated: Optional[bool]



