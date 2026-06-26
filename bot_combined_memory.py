"""
bot_combined_memory.py — объединённый Telegram-бот с короткой и долгой памятью.

Короткая память: последние N сообщений диалога в RAM на каждого пользователя.
Долгая память: загруженный документ → эмбеддинги → ChromaDB → RAG-контекст.

Зависимости:
    pip install -r requirements.txt

Переменные окружения (.env):
    BOT_TOKEN, PROXYAPI_KEY, PROXYAPI_BASE_URL
    DEFAULT_MODEL, EMBEDDING_MODEL
    DEFAULT_TEMPERATURE, DEFAULT_MAX_TOKENS
"""

import asyncio
import logging
import os
import re
import uuid
from collections import defaultdict, deque
from pathlib import Path
from typing import Deque, Dict, List, Tuple

import chromadb
from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command, CommandStart
from aiogram.types import Message
from docx import Document as DocxDocument
from dotenv import load_dotenv
from openai import AsyncOpenAI
from pypdf import PdfReader

# ---------------------------------------------------------------------------
# Настройки
# ---------------------------------------------------------------------------

load_dotenv()

BOT_TOKEN = os.getenv("BOT_TOKEN")
PROXYAPI_KEY = os.getenv("PROXYAPI_KEY")
PROXYAPI_BASE_URL = os.getenv(
    "PROXYAPI_BASE_URL", "https://api.proxyapi.ru/openai/v1"
)
DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", "gpt-4o-mini")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
DEFAULT_TEMPERATURE = float(os.getenv("DEFAULT_TEMPERATURE", "0.7"))
DEFAULT_MAX_TOKENS = int(os.getenv("DEFAULT_MAX_TOKENS", "1500"))

MAX_HISTORY_MESSAGES = 10

DOCUMENTS_DIR = Path("./documents")
CHROMA_DIR = Path("./memory")

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K_CHUNKS = 4

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx"}

SYSTEM_PROMPT = (
    "Ты дружелюбный Telegram-ассистент. Отвечай на русском языке, если пользователь "
    "не просит иного. Учитывай историю диалога — помни, о чём вы уже говорили.\n\n"
    "Если в сообщении пользователя есть блок «Контекст из документа», опирайся на него "
    "при ответах о содержимом документа. Не выдумывай факты, которых нет в контексте. "
    "Если в документе нет нужной информации — скажи об этом честно."
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Короткая память
# ---------------------------------------------------------------------------

ChatHistory = Deque[dict]
memory: Dict[int, ChatHistory] = defaultdict(
    lambda: deque(maxlen=MAX_HISTORY_MESSAGES)
)


def get_history(user_id: int) -> List[dict]:
    return list(memory[user_id])


def append_to_history(user_id: int, role: str, content: str) -> None:
    memory[user_id].append({"role": role, "content": content})


def clear_history(user_id: int) -> None:
    memory[user_id].clear()


# ---------------------------------------------------------------------------
# OpenAI + ChromaDB
# ---------------------------------------------------------------------------

openai_client = AsyncOpenAI(
    api_key=PROXYAPI_KEY,
    base_url=PROXYAPI_BASE_URL,
)

chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))


def _collection_name(user_id: int) -> str:
    return f"user_{user_id}"


def _get_collection(user_id: int):
    return chroma_client.get_or_create_collection(
        name=_collection_name(user_id),
        metadata={"hnsw:space": "cosine"},
    )


def _user_documents_dir(user_id: int) -> Path:
    path = DOCUMENTS_DIR / str(user_id)
    path.mkdir(parents=True, exist_ok=True)
    return path


# ---------------------------------------------------------------------------
# Документы и эмбеддинги
# ---------------------------------------------------------------------------


def _extract_text_from_pdf(file_path: Path) -> str:
    reader = PdfReader(str(file_path))
    pages = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            pages.append(text)
    return "\n".join(pages)


def _extract_text_from_docx(file_path: Path) -> str:
    doc = DocxDocument(str(file_path))
    return "\n".join(p.text for p in doc.paragraphs if p.text.strip())


def _extract_text_from_txt(file_path: Path) -> str:
    for encoding in ("utf-8", "cp1251", "latin-1"):
        try:
            return file_path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    return file_path.read_text(encoding="utf-8", errors="replace")


def _normalize_whitespace(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split_into_chunks(
    text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP
) -> List[str]:
    text = _normalize_whitespace(text)
    if not text:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: List[str] = []
    current = ""

    def flush() -> None:
        nonlocal current
        if current.strip():
            chunks.append(current.strip())
        current = ""

    for paragraph in paragraphs:
        if len(paragraph) <= chunk_size:
            candidate = f"{current}\n\n{paragraph}".strip() if current else paragraph
            if len(candidate) <= chunk_size:
                current = candidate
            else:
                flush()
                current = paragraph
        else:
            flush()
            sentences = re.split(r"(?<=[.!?…])\s+", paragraph)
            buffer = ""
            for sentence in sentences:
                if not sentence:
                    continue
                candidate = f"{buffer} {sentence}".strip() if buffer else sentence
                if len(candidate) <= chunk_size:
                    buffer = candidate
                else:
                    if buffer:
                        chunks.append(buffer)
                    while len(sentence) > chunk_size:
                        chunks.append(sentence[:chunk_size])
                        sentence = sentence[chunk_size - overlap :]
                    buffer = sentence
            if buffer:
                chunks.append(buffer)

    flush()

    if overlap > 0 and len(chunks) > 1:
        overlapped: List[str] = []
        for i, chunk in enumerate(chunks):
            if i == 0:
                overlapped.append(chunk)
                continue
            tail = chunks[i - 1][-overlap:]
            merged = f"{tail} {chunk}".strip()
            overlapped.append(merged[: chunk_size + overlap])
        return overlapped

    return chunks


def load_document(file_path: Path) -> Tuple[str, List[str]]:
    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Неподдерживаемый формат: {suffix}. "
            f"Допустимо: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    if suffix == ".pdf":
        raw_text = _extract_text_from_pdf(file_path)
    elif suffix == ".docx":
        raw_text = _extract_text_from_docx(file_path)
    else:
        raw_text = _extract_text_from_txt(file_path)

    raw_text = _normalize_whitespace(raw_text)
    if not raw_text:
        raise ValueError("Не удалось извлечь текст из файла (файл пуст или нечитаем).")

    chunks = _split_into_chunks(raw_text)
    if not chunks:
        raise ValueError("После разбиения документ не содержит текстовых фрагментов.")

    return raw_text, chunks


async def _create_embeddings(texts: List[str]) -> List[List[float]]:
    batch_size = 100
    all_embeddings: List[List[float]] = []

    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        response = await openai_client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=batch,
        )
        sorted_data = sorted(response.data, key=lambda item: item.index)
        all_embeddings.extend(item.embedding for item in sorted_data)

    return all_embeddings


async def embed_chunks(chunks: List[str], user_id: int, doc_name: str) -> int:
    try:
        chroma_client.delete_collection(_collection_name(user_id))
    except Exception:
        pass
    collection = _get_collection(user_id)

    embeddings = await _create_embeddings(chunks)

    ids = [f"{user_id}_{uuid.uuid4().hex}" for _ in chunks]
    metadatas = [
        {"user_id": str(user_id), "doc_name": doc_name, "chunk_index": str(i)}
        for i in range(len(chunks))
    ]

    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=chunks,
        metadatas=metadatas,
    )

    logger.info(
        "Индексирован документ '%s' для user_id=%s: %s фрагментов",
        doc_name,
        user_id,
        len(chunks),
    )
    return len(chunks)


async def retrieve_context(
    question: str,
    user_id: int,
    top_k: int = TOP_K_CHUNKS,
) -> str:
    collection = _get_collection(user_id)
    if collection.count() == 0:
        return ""

    query_embedding = (await _create_embeddings([question]))[0]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas"],
    )

    documents = results.get("documents", [[]])[0]
    if not documents:
        return ""

    parts: List[str] = []
    metadatas = results.get("metadatas", [[]])[0]
    for i, doc_text in enumerate(documents):
        meta = metadatas[i] if i < len(metadatas) else {}
        doc_name = meta.get("doc_name", "документ")
        chunk_index = meta.get("chunk_index", str(i))
        parts.append(f"[{doc_name}, фрагмент {chunk_index}]\n{doc_text}")

    return "\n\n---\n\n".join(parts)


def user_has_indexed_document(user_id: int) -> bool:
    try:
        collection = chroma_client.get_collection(_collection_name(user_id))
        return collection.count() > 0
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Генерация ответа (короткая + долгая память)
# ---------------------------------------------------------------------------


async def generate_reply(user_id: int, user_text: str) -> str:
    """
    Собирает системный промпт, RAG-контекст (если есть документ),
    историю диалога и текущее сообщение пользователя.
    """
    context = await retrieve_context(user_text, user_id)

    if context:
        user_message = (
            f"Контекст из документа:\n\n{context}\n\n"
            f"Сообщение пользователя: {user_text}"
        )
    else:
        user_message = user_text

    messages: List[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(get_history(user_id))
    messages.append({"role": "user", "content": user_message})

    response = await openai_client.chat.completions.create(
        model=DEFAULT_MODEL,
        messages=messages,
        temperature=DEFAULT_TEMPERATURE,
        max_tokens=DEFAULT_MAX_TOKENS,
    )

    return response.choices[0].message.content or "Извините, не удалось сформировать ответ."


async def send_long_reply(message: Message, text: str) -> None:
    if len(text) <= 4096:
        await message.answer(text)
    else:
        for i in range(0, len(text), 4096):
            await message.answer(text[i : i + 4096])


# ---------------------------------------------------------------------------
# Telegram-бот
# ---------------------------------------------------------------------------

bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()


@dp.message(CommandStart())
async def cmd_start(message: Message) -> None:
    await message.answer(
        "Привет! Я бот с короткой и долгой памятью.\n\n"
        f"• Короткая память — помню последние {MAX_HISTORY_MESSAGES} сообщений диалога.\n"
        "• Долгая память — загрузите PDF, TXT или DOCX и задавайте вопросы по документу.\n\n"
        "Обе памяти работают вместе: я учитываю и историю беседы, и содержимое документа.\n\n"
        "Команды:\n"
        "/history — сколько сообщений в короткой памяти\n"
        "/status — статус загруженного документа\n"
        "/clear_chat — очистить историю диалога\n"
        "/clear_doc — удалить документ и индекс"
    )


@dp.message(Command("history"))
async def cmd_history(message: Message) -> None:
    count = len(memory[message.from_user.id])
    await message.answer(
        f"Короткая память: {count} из {MAX_HISTORY_MESSAGES} сообщений."
    )


@dp.message(Command("status"))
async def cmd_status(message: Message) -> None:
    user_id = message.from_user.id
    if user_has_indexed_document(user_id):
        collection = chroma_client.get_collection(_collection_name(user_id))
        count = collection.count()
        await message.answer(
            f"Долгая память: документ проиндексирован ({count} фрагментов)."
        )
    else:
        await message.answer(
            "Долгая память: документ не загружен. Отправьте PDF, TXT или DOCX."
        )


@dp.message(Command("clear_chat"))
async def cmd_clear_chat(message: Message) -> None:
    clear_history(message.from_user.id)
    await message.answer("История диалога (короткая память) очищена.")


@dp.message(Command("clear_doc"))
async def cmd_clear_doc(message: Message) -> None:
    user_id = message.from_user.id
    try:
        chroma_client.delete_collection(_collection_name(user_id))
    except Exception:
        pass

    user_dir = DOCUMENTS_DIR / str(user_id)
    if user_dir.exists():
        for file_path in user_dir.iterdir():
            if file_path.is_file():
                file_path.unlink(missing_ok=True)

    await message.answer("Документ и индекс (долгая память) удалены.")


@dp.message(F.document)
async def handle_document(message: Message) -> None:
    document = message.document
    if not document.file_name:
        await message.answer("Не удалось определить имя файла.")
        return

    suffix = Path(document.file_name).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        await message.answer(
            f"Формат {suffix} не поддерживается.\n"
            f"Допустимо: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )
        return

    user_id = message.from_user.id
    await bot.send_chat_action(message.chat.id, "typing")
    status_msg = await message.answer("Загружаю и индексирую документ, подождите…")

    try:
        user_dir = _user_documents_dir(user_id)
        local_path = user_dir / document.file_name

        file = await bot.get_file(document.file_id)
        await bot.download_file(file.file_path, destination=local_path)

        _, chunks = load_document(local_path)
        chunk_count = await embed_chunks(chunks, user_id, document.file_name)

        await status_msg.edit_text(
            f"Документ «{document.file_name}» сохранён и проиндексирован.\n"
            f"Фрагментов в долгой памяти: {chunk_count}.\n"
            "Теперь можно задавать вопросы — я учту и документ, и историю диалога."
        )
    except ValueError as exc:
        logger.warning("Ошибка обработки документа (user_id=%s): %s", user_id, exc)
        await status_msg.edit_text(f"Не удалось обработать файл: {exc}")
    except Exception:
        logger.exception("Сбой при индексации документа (user_id=%s)", user_id)
        await status_msg.edit_text(
            "Произошла ошибка при индексации. Попробуйте другой файл или позже."
        )


@dp.message(F.text)
async def handle_text(message: Message) -> None:
    user_id = message.from_user.id
    user_text = (message.text or "").strip()

    if not user_text:
        await message.answer("Пожалуйста, отправьте текстовое сообщение.")
        return

    if user_text.startswith("/"):
        return

    await bot.send_chat_action(message.chat.id, "typing")

    try:
        reply_text = await generate_reply(user_id, user_text)
    except Exception:
        logger.exception("Ошибка при обращении к API (user_id=%s)", user_id)
        await message.answer("Не удалось получить ответ от модели. Попробуйте позже.")
        return

    await send_long_reply(message, reply_text)

    append_to_history(user_id, "user", user_text)
    append_to_history(user_id, "assistant", reply_text)


async def main() -> None:
    if not BOT_TOKEN:
        raise RuntimeError("Переменная окружения BOT_TOKEN не задана.")
    if not PROXYAPI_KEY:
        raise RuntimeError("Переменная окружения PROXYAPI_KEY не задана.")

    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    logger.info(
        "Бот запущен. Модель: %s, эмбеддинги: %s, короткая память: %s сообщений",
        DEFAULT_MODEL,
        EMBEDDING_MODEL,
        MAX_HISTORY_MESSAGES,
    )
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
