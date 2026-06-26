"""
Telegram-бот с долгой памятью (документ → эмбеддинги → ChromaDB → RAG-ответы).

Зависимости:
    pip install aiogram openai python-dotenv chromadb pypdf python-docx

Переменные окружения (.env или системные):
    BOT_TOKEN          — токен Telegram-бота
    PROXYAPI_KEY       — ключ ProxyAPI (OpenAI-совместимый API)
    PROXYAPI_BASE_URL  — базовый URL API (по умолчанию https://api.proxyapi.ru/openai/v1)
    DEFAULT_MODEL      — модель чата (по умолчанию gpt-4o-mini)
    EMBEDDING_MODEL    — модель эмбеддингов (по умолчанию text-embedding-3-small)
"""

import asyncio
import logging
import os
import re
import uuid
from pathlib import Path
from typing import List, Tuple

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
DEFAULT_TEMPERATURE = float(os.getenv("DEFAULT_TEMPERATURE", "0.2"))
DEFAULT_MAX_TOKENS = int(os.getenv("DEFAULT_MAX_TOKENS", "1500"))

# Папки для хранения документов и векторной БД
DOCUMENTS_DIR = Path("./documents")
CHROMA_DIR = Path("./memory")

# Размер фрагмента текста при индексации (~500 символов)
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# Сколько фрагментов подставлять в контекст при ответе
TOP_K_CHUNKS = 4

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx"}

SYSTEM_PROMPT = (
    "Ты ассистент, который отвечает строго на основе предоставленного контекста из документа. "
    "Если в контексте нет информации для ответа — честно скажи, что в документе этого нет. "
    "Не выдумывай факты. Отвечай на русском языке, если пользователь не просит иного."
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# OpenAI-клиент через ProxyAPI
# ---------------------------------------------------------------------------

openai_client = AsyncOpenAI(
    api_key=PROXYAPI_KEY,
    base_url=PROXYAPI_BASE_URL,
)

# ---------------------------------------------------------------------------
# ChromaDB (persistent storage)
# ---------------------------------------------------------------------------

chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))


def _collection_name(user_id: int) -> str:
    """Имя коллекции ChromaDB для конкретного пользователя."""
    return f"user_{user_id}"


def _get_collection(user_id: int):
    """Возвращает (или создаёт) коллекцию пользователя без встроенной embedding-функции."""
    return chroma_client.get_or_create_collection(
        name=_collection_name(user_id),
        metadata={"hnsw:space": "cosine"},
    )


def _user_documents_dir(user_id: int) -> Path:
    """Папка для сохранения загруженных файлов пользователя."""
    path = DOCUMENTS_DIR / str(user_id)
    path.mkdir(parents=True, exist_ok=True)
    return path


# ---------------------------------------------------------------------------
# Работа с документами и эмбеддингами
# ---------------------------------------------------------------------------


def _extract_text_from_pdf(file_path: Path) -> str:
    """Извлекает текст из PDF постранично."""
    reader = PdfReader(str(file_path))
    pages = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            pages.append(text)
    return "\n".join(pages)


def _extract_text_from_docx(file_path: Path) -> str:
    """Извлекает текст из DOCX (абзацы)."""
    doc = DocxDocument(str(file_path))
    return "\n".join(p.text for p in doc.paragraphs if p.text.strip())


def _extract_text_from_txt(file_path: Path) -> str:
    """Читает TXT с попыткой разных кодировок."""
    for encoding in ("utf-8", "cp1251", "latin-1"):
        try:
            return file_path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    return file_path.read_text(encoding="utf-8", errors="replace")


def _normalize_whitespace(text: str) -> str:
    """Сжимает лишние пробелы и переносы строк."""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split_into_chunks(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """
    Разбивает текст на фрагменты фиксированного размера.
    Сначала по абзацам, затем по предложениям, при необходимости — жёстко по символам.
    """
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
            # Длинный абзац — режем по предложениям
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
                    # Если одно предложение длиннее chunk_size — режем по символам
                    while len(sentence) > chunk_size:
                        chunks.append(sentence[:chunk_size])
                        sentence = sentence[chunk_size - overlap :]
                    buffer = sentence
            if buffer:
                chunks.append(buffer)

    flush()

    # Добавляем перекрытие между соседними чанками для лучшего поиска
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
    """
    Загружает документ с диска, извлекает текст и разбивает на фрагменты.

    Поддерживаемые форматы: PDF, TXT, DOCX.
    Возвращает (полный_текст, список_чанков).
    """
    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Неподдерживаемый формат: {suffix}. Допустимо: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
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
    """Получает векторные представления списка текстов через OpenAI Embeddings API."""
    # API принимает батчами; для больших документов отправляем порциями
    batch_size = 100
    all_embeddings: List[List[float]] = []

    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        response = await openai_client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=batch,
        )
        # Сортируем по index — API может вернуть не по порядку
        sorted_data = sorted(response.data, key=lambda item: item.index)
        all_embeddings.extend(item.embedding for item in sorted_data)

    return all_embeddings


async def embed_chunks(
    chunks: List[str],
    user_id: int,
    doc_name: str,
) -> int:
    """
    Конвертирует фрагменты текста в эмбеддинги и сохраняет их в ChromaDB.

    Перед добавлением очищает предыдущие данные пользователя (один активный документ).
    Возвращает количество сохранённых фрагментов.
    """
    collection = _get_collection(user_id)

    # Новый документ заменяет предыдущий индекс пользователя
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
    """
    Ищет в ChromaDB фрагменты, наиболее релевантные вопросу.
    Возвращает объединённый текст контекста для передачи в ChatCompletion.
    """
    collection = _get_collection(user_id)
    if collection.count() == 0:
        return ""

    query_embedding = (await _create_embeddings([question]))[0]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    documents = results.get("documents", [[]])[0]
    if not documents:
        return ""

    # Собираем контекст с пометками источника
    parts: List[str] = []
    metadatas = results.get("metadatas", [[]])[0]
    for i, doc_text in enumerate(documents):
        meta = metadatas[i] if i < len(metadatas) else {}
        doc_name = meta.get("doc_name", "документ")
        chunk_index = meta.get("chunk_index", str(i))
        parts.append(f"[{doc_name}, фрагмент {chunk_index}]\n{doc_text}")

    return "\n\n---\n\n".join(parts)


async def answer_question(question: str, user_id: int) -> str:
    """
    RAG-пайплайн: поиск релевантного контекста + ответ модели строго по документу.
    """
    context = await retrieve_context(question, user_id)
    if not context:
        return (
            "У вас пока нет загруженного документа. "
            "Отправьте файл PDF, TXT или DOCX, затем задайте вопрос."
        )

    user_message = (
        f"Контекст из документа:\n\n{context}\n\n"
        f"Вопрос пользователя: {question}\n\n"
        "Ответь только на основе контекста выше."
    )

    response = await openai_client.chat.completions.create(
        model=DEFAULT_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        temperature=DEFAULT_TEMPERATURE,
        max_tokens=DEFAULT_MAX_TOKENS,
    )

    return response.choices[0].message.content or "Не удалось сформировать ответ."


def user_has_indexed_document(user_id: int) -> bool:
    """Проверяет, есть ли у пользователя проиндексированный документ."""
    try:
        collection = chroma_client.get_collection(_collection_name(user_id))
        return collection.count() > 0
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Telegram-бот (aiogram 3.x)
# ---------------------------------------------------------------------------

bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()


@dp.message(CommandStart())
async def cmd_start(message: Message) -> None:
    """Приветствие и инструкция по использованию."""
    await message.answer(
        "Привет! Я бот с долгой памятью по документам.\n\n"
        "Как пользоваться:\n"
        "1. Отправьте файл PDF, TXT или DOCX\n"
        "2. Дождитесь сообщения об успешной индексации\n"
        "3. Задавайте вопросы по содержимому документа\n\n"
        "Команды:\n"
        "/status — есть ли загруженный документ\n"
        "/clear — удалить документ и индекс из памяти"
    )


@dp.message(Command("status"))
async def cmd_status(message: Message) -> None:
    """Показывает, проиндексирован ли документ у пользователя."""
    user_id = message.from_user.id
    if user_has_indexed_document(user_id):
        collection = chroma_client.get_collection(_collection_name(user_id))
        count = collection.count()
        await message.answer(f"Документ в памяти: {count} фрагментов. Можно задавать вопросы.")
    else:
        await message.answer("Документ не загружен. Отправьте PDF, TXT или DOCX.")


@dp.message(Command("clear"))
async def cmd_clear(message: Message) -> None:
    """Удаляет векторный индекс и сохранённые файлы пользователя."""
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

    await message.answer("Документ и индекс удалены из памяти.")


@dp.message(F.document)
async def handle_document(message: Message) -> None:
    """
    Обработка загруженного файла:
    1. Скачивание и сохранение на диск
    2. Извлечение текста и разбиение на чанки (load_document)
    3. Эмбеддинги и запись в ChromaDB (embed_chunks)
    """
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

        # Скачиваем файл из Telegram
        file = await bot.get_file(document.file_id)
        await bot.download_file(file.file_path, destination=local_path)

        # Извлекаем текст и режем на фрагменты
        _, chunks = load_document(local_path)

        # Эмбеддинги → ChromaDB
        chunk_count = await embed_chunks(chunks, user_id, document.file_name)

        await status_msg.edit_text(
            f"Документ «{document.file_name}» сохранён и проиндексирован.\n"
            f"Фрагментов в памяти: {chunk_count}.\n"
            "Теперь задайте вопрос по содержимому."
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
async def handle_question(message: Message) -> None:
    """
    Ответ на текстовый вопрос пользователя по загруженному документу (RAG).
    """
    user_text = (message.text or "").strip()
    if not user_text or user_text.startswith("/"):
        return

    user_id = message.from_user.id
    await bot.send_chat_action(message.chat.id, "typing")

    try:
        reply = await answer_question(user_text, user_id)
    except Exception:
        logger.exception("Ошибка при ответе на вопрос (user_id=%s)", user_id)
        await message.answer("Не удалось получить ответ. Попробуйте позже.")
        return

    # Telegram ограничивает длину сообщения — при необходимости режем
    if len(reply) <= 4096:
        await message.answer(reply)
    else:
        for i in range(0, len(reply), 4096):
            await message.answer(reply[i : i + 4096])


async def main() -> None:
    """Точка входа: проверка ENV, подготовка папок и запуск polling."""
    if not BOT_TOKEN:
        raise RuntimeError("Переменная окружения BOT_TOKEN не задана.")
    if not PROXYAPI_KEY:
        raise RuntimeError("Переменная окружения PROXYAPI_KEY не задана.")

    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    logger.info(
        "Бот с долгой памятью запущен. Модель: %s, эмбеддинги: %s",
        DEFAULT_MODEL,
        EMBEDDING_MODEL,
    )
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
