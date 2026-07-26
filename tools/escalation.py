import uuid
from datetime import datetime


def create_ticket(query: str, reason: str) -> dict:
    """Заглушка, в проде создание тикета в БД"""
    ticket = {
        "id": str(uuid.uuid4())[:8].strip(),
        "query": query,
        "reason": reason,
        "created_at": datetime.now().isoformat(),
    }
    print(f"[ESCALATION] Создан тикет: {ticket}")
    return ticket