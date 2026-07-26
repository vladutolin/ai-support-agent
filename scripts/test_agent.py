from agents.graph import build_agent_graph
import time

if __name__ == "__main__":
    print('start')
    start_time = time.time()

    agent = build_agent_graph()
    test_queries = [
        "у меня не работает пропуск, помогите",
        "Можно ли взять отпуск, если работаю менее 6 месяцев?",
    ]


    for q in test_queries:
        print(f"\n{'=' * 50}\nЗапрос: {q}\n{'=' * 50}")
        result = agent.invoke({"user_query": q})
        print(f"Тип: {result.get('query_type')}")
        print(f"Ответ: {result.get('answer')}")

    process_time = (time.time() - start_time)
    print(f"Время выполнения: {process_time:.4f} сек")
