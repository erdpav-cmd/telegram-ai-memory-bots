"""
Telegram-бот с короткой памятью (последние N сообщений в RAM на каждого пользователя).

Зависимости:
    pip install aiogram openai python-dotenv

Переменные окружения (.env или системные):
    BOT_TOKEN          — токен Telegram-бота
    PROXYAPI_KEY       — ключ ProxyAPI (OpenAI-совместимый API)
    PROXYAPI_BASE_URL  — базовый URL API (по умолчанию https://api.proxyapi.ru/openai/v1)
    DEFAULT_MODEL      — модель OpenAI (по умолчанию gpt-4o-mini)
    DEFAULT_TEMPERATURE
    DEFAULT_MAX_TOKENS
"""

import asyncio
import logging
import os
from collections import defaultdict, deque
from typing import Deque, Dict, List

from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command, CommandStart
from aiogram.types import Message
from dotenv import load_dotenv
from openai import AsyncOpenAI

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
DEFAULT_TEMPERATURE = float(os.getenv("DEFAULT_TEMPERATURE", "0.7"))
DEFAULT_MAX_TOKENS = int(os.getenv("DEFAULT_MAX_TOKENS", "1000"))

# Сколько последних сообщений диалога хранить для каждого user_id
MAX_HISTORY_MESSAGES = 10

# Системный промпт задаёт поведение ассистента
SYSTEM_PROMPT = (
    "Ты дружелюбный Telegram-ассистент. Отвечай кратко и по делу на русском языке, "
    "если пользователь не просит иного."
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Короткая память: user_id -> очередь последних сообщений {role, content}
# ---------------------------------------------------------------------------

ChatHistory = Deque[dict]
memory: Dict[int, ChatHistory] = defaultdict(
    lambda: deque(maxlen=MAX_HISTORY_MESSAGES)
)


def get_history(user_id: int) -> List[dict]:
    """Возвращает копию истории диалога пользователя."""
    return list(memory[user_id])


def append_to_history(user_id: int, role: str, content: str) -> None:
    """Добавляет сообщение в историю; старые автоматически отбрасываются (deque)."""
    memory[user_id].append({"role": role, "content": content})


def clear_history(user_id: int) -> None:
    """Очищает историю конкретного пользователя."""
    memory[user_id].clear()


# ---------------------------------------------------------------------------
# OpenAI-клиент через ProxyAPI
# ---------------------------------------------------------------------------

openai_client = AsyncOpenAI(
    api_key=PROXYAPI_KEY,
    base_url=PROXYAPI_BASE_URL,
)


async def generate_reply(user_id: int, user_text: str) -> str:
    """
    Отправляет модели системный промпт, историю диалога и текущее сообщение.
    Возвращает текст ответа ассистента.
    """
    # История без текущего сообщения — оно передаётся отдельно в конце
    messages: List[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(get_history(user_id))
    messages.append({"role": "user", "content": user_text})

    response = await openai_client.chat.completions.create(
        model=DEFAULT_MODEL,
        messages=messages,
        temperature=DEFAULT_TEMPERATURE,
        max_tokens=DEFAULT_MAX_TOKENS,
    )

    return response.choices[0].message.content or "Извините, не удалось сформировать ответ."


# ---------------------------------------------------------------------------
# Telegram-бот (aiogram 3.x)
# ---------------------------------------------------------------------------

bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()


@dp.message(CommandStart())
async def cmd_start(message: Message) -> None:
    """Приветствие и краткая справка."""
    await message.answer(
        "Привет! Я бот с короткой памятью.\n"
        f"Я помню последние {MAX_HISTORY_MESSAGES} сообщений нашего диалога.\n\n"
        "Команды:\n"
        "/clear — очистить историю\n"
        "/history — показать, сколько сообщений в памяти"
    )


@dp.message(Command("clear"))
async def cmd_clear(message: Message) -> None:
    """Сброс короткой памяти для пользователя."""
    clear_history(message.from_user.id)
    await message.answer("История диалога очищена.")


@dp.message(Command("history"))
async def cmd_history(message: Message) -> None:
    """Показывает размер буфера памяти (для отладки)."""
    count = len(memory[message.from_user.id])
    await message.answer(f"В памяти: {count} из {MAX_HISTORY_MESSAGES} сообщений.")


@dp.message(F.text)
async def handle_text(message: Message) -> None:
    """
    Основной обработчик:
    1. Берём текст пользователя
    2. Запрашиваем ответ у модели (история + текущее сообщение)
    3. Отправляем ответ в Telegram
    4. Сохраняем оба сообщения в короткую память
    """
    user_id = message.from_user.id
    user_text = message.text.strip()

    if not user_text:
        await message.answer("Пожалуйста, отправьте текстовое сообщение.")
        return

    # Показываем индикатор «печатает…»
    await bot.send_chat_action(message.chat.id, "typing")

    try:
        reply_text = await generate_reply(user_id, user_text)
    except Exception:
        logger.exception("Ошибка при обращении к OpenAI API (user_id=%s)", user_id)
        await message.answer(
            "Не удалось получить ответ от модели. Попробуйте позже."
        )
        return

    await message.answer(reply_text)

    # После успешного ответа обновляем историю
    append_to_history(user_id, "user", user_text)
    append_to_history(user_id, "assistant", reply_text)


async def main() -> None:
    """Точка входа: проверка ENV и запуск long polling."""
    if not BOT_TOKEN:
        raise RuntimeError("Переменная окружения BOT_TOKEN не задана.")
    if not PROXYAPI_KEY:
        raise RuntimeError("Переменная окружения PROXYAPI_KEY не задана.")

    logger.info("Бот запущен. Модель: %s", DEFAULT_MODEL)
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
