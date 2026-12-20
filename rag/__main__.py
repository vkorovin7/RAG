import argparse
import json
import uuid
from pathlib import Path

from dotenv import load_dotenv

from rag.evaluation import evaluate, remote_experiment, sync_dataset
from rag.observability import langfuse_client
from rag.pipeline import DEFAULT_THRESHOLD, ask
from rag.store import ROOT, VAR, Store


def main():
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description="RAG базы знаний «Маяк»")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("ingest", help="Пересоздать коллекцию Qdrant")
    chat = commands.add_parser("chat", help="Задать несколько вопросов в интерактивном режиме")
    chat.add_argument("--thread", default="interactive")
    chat.add_argument("--llm", action="store_true", help="Использовать OpenAI для генерации")
    demo = commands.add_parser("demo", help="Сохранить примеры ответов и трасс")
    demo.add_argument("--output", type=Path, default=ROOT / "var/demo.json")
    question = commands.add_parser("ask", help="Задать вопрос")
    question.add_argument("question")
    question.add_argument("--thread", default="demo")
    question.add_argument("--llm", action="store_true", help="Использовать OpenAI для генерации")
    question.add_argument("--k", type=int, default=3)
    question.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    evaluation = commands.add_parser("evaluate", help="Оценить поиск по разметке")
    evaluation.add_argument("--k", type=int, default=3)
    evaluation.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    evaluation.add_argument("--output", type=Path, default=ROOT / "var/evaluation.json")
    commands.add_parser("langfuse-sync", help="Создать датасет в Langfuse")
    remote = commands.add_parser("langfuse-eval", help="Запустить эксперимент в Langfuse")
    remote.add_argument("--k", type=int, default=3)
    remote.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    args = parser.parse_args()
    if hasattr(args, "k") and args.k < 1:
        parser.error("--k должен быть положительным")
    if hasattr(args, "threshold") and not -1 <= args.threshold <= 1:
        parser.error("--threshold должен быть от -1 до 1")
    if args.command.startswith("langfuse-"):
        client = langfuse_client()
        if client is None:
            parser.error("Укажите LANGFUSE_PUBLIC_KEY и LANGFUSE_SECRET_KEY в .env")
        if args.command == "langfuse-sync":
            sync_dataset(client)
            print("Датасет mayak-vector-search-v1 синхронизирован")
            client.flush()
            return
    store = Store()
    try:
        if args.command == "ingest":
            print(f"Записано чанков: {store.ingest()}")
        elif args.command == "demo":
            thread = f"demo-{uuid.uuid4()}"
            results = [
                ask(store, "Сколько дней даётся на возврат покупки?", thread),
                ask(store, "А когда вернут деньги?", thread),
                ask(store, "Какая температура на поверхности Марса?", thread + "-other"),
            ]
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
            run_ids = {r["run_id"] for r in results}
            traces = (VAR / "traces.jsonl").read_text(encoding="utf-8").splitlines()
            trace_output = args.output.with_name(args.output.stem + "-traces.jsonl")
            trace_output.write_text("".join(line + "\n" for line in traces
                                            if json.loads(line)["run_id"] in run_ids), encoding="utf-8")
            print(f"Примеры: {args.output}; трассы: {trace_output}")
        elif args.command == "ask":
            print(json.dumps(ask(store, args.question, args.thread, args.k, args.threshold,
                                 args.llm), ensure_ascii=False, indent=2))
        elif args.command == "chat":
            thread = args.thread
            print("Введите вопрос. /new — новый диалог, /exit — выход.")
            while True:
                try:
                    question = input("Вы: ").strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    break
                if question == "/exit":
                    break
                if question == "/new":
                    thread = f"chat-{uuid.uuid4()}"
                    print("Новый диалог.")
                    continue
                if not question:
                    continue
                result = ask(store, question, thread, use_llm=args.llm)
                print(f"Маяк: {result['answer']}")
                print(f"Чанки: {', '.join(result['cited_chunk_ids']) or 'нет'}")
                print(f"Запуск: {result['run_id']}")
        elif args.command == "evaluate":
            report = evaluate(store, args.k, args.threshold, args.output)
            print(json.dumps(report["averages"], ensure_ascii=False, indent=2))
            print(f"Отчёт: {args.output}")
        elif args.command == "langfuse-eval":
            result = remote_experiment(client, store, args.k, args.threshold)
            print(f"Эксперимент: {result.dataset_run_url or result.experiment_id}")
            client.flush()
    finally:
        store.close()
        client = langfuse_client()
        if client:
            client.flush()


if __name__ == "__main__":
    main()
