import time
from contextlib import asynccontextmanager
from fastapi import FastAPI
from pydantic import BaseModel

from agents.graph import build_agent_graph

from rag.vectorstore import load_vectorstore


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Код до yield выполняется ПРИ СТАРТЕ сервера
    print("Прогрев: загружаю модель эмбеддингов...")
    start = time.time()
    vectorstore = load_vectorstore()  # форсируем загрузку сейчас, а не при первом запросе
    vectorstore.similarity_search_with_score('отпуск', k=1) # програв на запуске приложения, чтобы у первого запроса не было загрузки БД
    print(f"Готово за {time.time() - start:.2f} сек")
    yield


app = FastAPI(title="AI Agent Pilot", lifespan=lifespan)

agent = build_agent_graph()


class QueryRequest(BaseModel):
    query: str


class QueryResponse(BaseModel):
    query_type: str
    answer: str
    escalated: bool
    processing_time: float


@app.post("/agent/query", response_model=QueryResponse)
def query_agent(request: QueryRequest):
    start = time.time()
    result = agent.invoke({"user_query": request.query})

    return QueryResponse(
        query_type=result.get("query_type", "unknown"),
        answer=result.get("answer", ""),
        escalated=result.get("escalated", False),
        processing_time=round(time.time() - start, 2),
    )

