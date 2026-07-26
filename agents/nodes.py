from anthropic import Anthropic
from openai import OpenAI

from config.settings import ANTHROPIC_API_KEY, OPENAI_API_KEY, DEEPSEEK_API_KEY, OPENROUTER_API_KEY, GROQ_API_KEY
from rag.retriever import search_documents, format_context
from agents.state import AgentState
from tools.escalation import create_ticket

from pydantic import BaseModel
from typing import Literal

# client = Anthropic(api_key=ANTHROPIC_API_KEY)
# MODEL = "claude-sonnet-4-6"
# client = OpenAI(api_key=OPENROUTER_API_KEY,
#                 base_url="https://openrouter.ai/api/v1")
#MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"

client = OpenAI(
    api_key=GROQ_API_KEY,
    base_url="https://api.groq.com/openai/v1",)
MODEL = "openai/gpt-oss-20b"


def classify_query(state: AgentState) -> dict:
    print("-----------NODE 1-------------")
    prompt = f"""Определи тип запроса пользователя. Ответь ровно одним словом:
"question" — если это вопрос, ответ на который может быть найден в документации, в документации нет контактов сотрудниокв. Она служит для того, чтобы отвечать на базовы вопросы
"escalation" — если это жалоба, проблема, нестандартная ситуация или прямая просьба о помощи человека, о связи с оператором или тех поддержкой

Запрос пользователя: {state['user_query']}

Ответ (только одно слово):"""

    print('======')
    print(prompt)
    print('======')
    response = client.chat.completions.create(
        model=MODEL,
        max_tokens=500,
        messages=[{"role": "user", "content": prompt}],
    )
    result = response.choices[0].message.content.strip().lower()
    #result = response.choices[0].message
    print(result)
    query_type = "escalation" if "escalation" in result else "question"
    return {"query_type": query_type}


def retrieve(state: AgentState) -> dict:
    print("-----------NODE 2-------------")
    results = search_documents(state['user_query'], k=4)
    return {
        "retrieved_context": format_context(results),
        "retrieved_sources": results,
    }


def generate_answer(state: AgentState) -> dict:
    print("-----------NODE 3-------------")
    prompt = f"""Ты — ассистент поддержки сотрудников компании. Отвечай на вопрос ТОЛЬКО на основе предоставленного контекста из внутренней документации. Если в контексте нет ответа — прямо скажи об этом, не придумывай.

    Контекст из документации:
    {state['retrieved_context']}

    Вопрос пользователя: {state['user_query']}

    Ответ:"""

    response = client.chat.completions.create(
        model=MODEL,
        max_tokens=2000,
        messages=[{"role": "user", "content": prompt}]
    )
    answer = response.choices[0].message.content.strip()
    uncertain_markers = ["не найдено", "нет информации", "не могу найти", "не содержит"]
    confident = not any(marker in answer.lower() for marker in uncertain_markers)
    print(answer)
    return {"answer": answer, "confident": confident}


def escalate(state: AgentState) -> dict:
    print("-----------NODE 4-------------")
    ticket = create_ticket(
        query=state["user_query"],
        reason="low_confidence" if state.get("retrieved_context") else "user_request",
    )
    return {
        "escalated": True,
        "answer": f"Не смог найти точный ответ в документации. Создал обращение #{ticket['id']} — с вами свяжется специалист.",
    }
