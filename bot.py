import asyncio
import base64
import io
import json
import logging
import os
import random
import string
from flask import Flask
from threading import Thread
from collections import defaultdict
from datetime import datetime
from typing import Any
from uuid import uuid4

from openai import AsyncOpenAI
from telegram import (
    Update,
    InlineQueryResultArticle,
    InputTextMessageContent,
    ReplyKeyboardMarkup,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
)
from telegram.constants import ParseMode, ChatAction
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    InlineQueryHandler,
    MessageHandler,
    filters,
)

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

# ── OpenAI client ─────────────────────────────────────────────────────────────

openai_client = AsyncOpenAI(
    api_key=os.environ["AI_INTEGRATIONS_OPENAI_API_KEY"],
    base_url=os.environ["AI_INTEGRATIONS_OPENAI_BASE_URL"],
)

SYSTEM_PROMPT = (
    "You are a helpful, concise assistant inside a Telegram bot. "
    "Answer questions directly and clearly. "
    "Keep responses under 3000 characters. "
    "Never refuse to answer — always try your best. "
    "When analyzing images, describe what you see in detail and answer any questions about them."
)
MAX_HISTORY = 20
AI_TIMEOUT = 90
IMAGE_TIMEOUT = 120

chat_histories: dict[int, list[dict[str, Any]]] = defaultdict(list)
messages_count = 0
images_count = 0
voice_count = 0
users: set[int] = set()

# ── Users persistence ─────────────────────────────────────────────────────────

USERS_FILE = "users.json"


def load_users() -> dict[str, Any]:
    try:
        with open(USERS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_users(users_data: dict[str, Any]) -> None:
    with open(USERS_FILE, "w", encoding="utf-8") as f:
        json.dump(users_data, f, ensure_ascii=False, indent=4)


# ── History helpers ───────────────────────────────────────────────────────────


def add_to_history(chat_id: int, role: str, content: str) -> None:
    chat_histories[chat_id].append({"role": role, "content": content})
    if len(chat_histories[chat_id]) > MAX_HISTORY:
        chat_histories[chat_id] = chat_histories[chat_id][-MAX_HISTORY:]


def clear_history(chat_id: int) -> None:
    chat_histories[chat_id] = []


# ── AI helpers ────────────────────────────────────────────────────────────────


async def ask_openai(prompt: str, chat_id: int | None = None) -> str:
    messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    if chat_id is not None:
        messages += chat_histories[chat_id]
    messages.append({"role": "user", "content": prompt})

    try:
        response = await asyncio.wait_for(
            openai_client.chat.completions.create(
                model="gpt-5-mini",
                messages=messages,  # type: ignore[arg-type]
                max_completion_tokens=800,
            ),
            timeout=AI_TIMEOUT,
        )
        answer = (response.choices[0].message.content or "").strip()
        if not answer:
            return "Не смог сформулировать ответ. Попробуйте переформулировать вопрос."
        if chat_id is not None:
            add_to_history(chat_id, "user", prompt)
            add_to_history(chat_id, "assistant", answer)
        return answer
    except asyncio.TimeoutError:
        logger.error("OpenAI request timed out")
        return "Запрос занял слишком много времени. Попробуйте ещё раз."
    except Exception as e:
        logger.error(f"OpenAI error: {e}")
        return "Произошла ошибка при обращении к AI. Попробуйте ещё раз."


async def ask_openai_vision(
    image_b64: str, question: str, chat_id: int | None = None
) -> str:
    messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    if chat_id is not None:
        messages += chat_histories[chat_id]

    messages.append(
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
                },
                {
                    "type": "text",
                    "text": question or "Что на этом изображении? Опиши подробно.",
                },
            ],
        }
    )

    try:
        response = await asyncio.wait_for(
            openai_client.chat.completions.create(
                model="gpt-5-mini",
                messages=messages,  # type: ignore[arg-type]
                max_completion_tokens=800,
            ),
            timeout=AI_TIMEOUT,
        )
        answer = (response.choices[0].message.content or "").strip()
        if not answer:
            return "Не удалось проанализировать изображение."
        if chat_id is not None:
            add_to_history(
                chat_id,
                "user",
                f"[Изображение] {question or 'Что на этом изображении?'}",
            )
            add_to_history(chat_id, "assistant", answer)
        return answer
    except asyncio.TimeoutError:
        logger.error("Vision request timed out")
        return "Запрос занял слишком много времени. Попробуйте ещё раз."
    except Exception as e:
        logger.error(f"Vision error: {e}")
        return "Произошла ошибка при анализе изображения. Попробуйте ещё раз."


async def generate_image(prompt: str) -> bytes | None:
    try:
        response = await asyncio.wait_for(
            openai_client.images.generate(
                model="gpt-image-1",
                prompt=prompt,
                size="1024x1024",
            ),
            timeout=IMAGE_TIMEOUT,
        )
        if not response.data:
            return None
        item = response.data[0]
        if item.b64_json is None:
            return None
        return base64.b64decode(item.b64_json)
    except asyncio.TimeoutError:
        logger.error("Image generation timed out")
        return None
    except Exception as e:
        logger.error(f"Image generation error: {e}")
        return None


async def transcribe_voice(audio_bytes: bytes) -> str:
    try:
        audio_file = io.BytesIO(audio_bytes)
        audio_file.name = "voice.ogg"
        transcript = await asyncio.wait_for(
            openai_client.audio.transcriptions.create(
                model="gpt-4o-mini-transcribe",
                file=audio_file,
                response_format="json",
            ),
            timeout=AI_TIMEOUT,
        )
        return transcript.text.strip()
    except asyncio.TimeoutError:
        return ""
    except Exception as e:
        logger.error(f"Transcription error: {e}")
        return ""


async def send_answer(update: Update, text: str) -> None:
    if update.message is None:
        return
    try:
        await update.message.reply_text(text, parse_mode=ParseMode.MARKDOWN)
    except Exception:
        try:
            await update.message.reply_text(text)
        except Exception as e:
            logger.error(f"Failed to send message: {e}")


# ── Handlers ──────────────────────────────────────────────────────────────────


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    global messages_count
    messages_count += 1
    if update.effective_user:
        users.add(update.effective_user.id)
    if update.message is None or update.effective_chat is None:
        return
    text = (update.message.text or "").strip()
    if not text:
        return
    chat_id = update.effective_chat.id
    await update.message.reply_chat_action(ChatAction.TYPING)
    answer = await ask_openai(text, chat_id=chat_id)
    await send_answer(update, answer)


async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None or update.effective_chat is None:
        return
    caption = (update.message.caption or "").strip()
    chat_id = update.effective_chat.id
    photos = update.message.photo
    if not photos:
        return
    await update.message.reply_chat_action(ChatAction.TYPING)
    photo_file = await context.bot.get_file(photos[-1].file_id)
    photo_bytes = bytes(await photo_file.download_as_bytearray())
    image_b64 = base64.b64encode(photo_bytes).decode("utf-8")
    answer = await ask_openai_vision(image_b64, caption, chat_id=chat_id)
    await send_answer(update, answer)


async def handle_voice(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    global voice_count
    voice_count += 1
    if update.message is None or update.effective_chat is None:
        return
    voice = update.message.voice or update.message.audio
    if not voice:
        return
    chat_id = update.effective_chat.id
    await update.message.reply_chat_action(ChatAction.TYPING)
    voice_file = await context.bot.get_file(voice.file_id)
    audio_bytes = bytes(await voice_file.download_as_bytearray())
    transcript = await transcribe_voice(audio_bytes)
    if not transcript:
        await update.message.reply_text(
            "Не удалось распознать голосовое сообщение. Попробуйте ещё раз или напишите текстом."
        )
        return
    await update.message.reply_text(
        f"🎙 *Вы сказали:* {transcript}", parse_mode=ParseMode.MARKDOWN
    )
    await update.message.reply_chat_action(ChatAction.TYPING)
    answer = await ask_openai(transcript, chat_id=chat_id)
    await send_answer(update, answer)


async def image_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    global images_count
    images_count += 1
    if update.message is None or update.effective_chat is None:
        return
    prompt = " ".join(context.args).strip() if context.args else ""
    if not prompt:
        await update.message.reply_text(
            "Напишите описание после команды.\nНапример: `/image закат над горами в стиле аниме`",
            parse_mode=ParseMode.MARKDOWN,
        )
        return
    chat_id = update.effective_chat.id
    await update.message.reply_text("🎨 Генерирую изображение, подождите...")
    await update.message.reply_chat_action(ChatAction.UPLOAD_PHOTO)
    image_bytes = await generate_image(prompt)
    if image_bytes is None:
        await update.message.reply_text(
            "Не удалось создать изображение. Попробуйте другое описание."
        )
        return
    add_to_history(chat_id, "user", f"[Генерация изображения] {prompt}")
    add_to_history(
        chat_id, "assistant", f"[Изображение сгенерировано по запросу: {prompt}]"
    )
    await context.bot.send_photo(
        chat_id=chat_id,
        photo=image_bytes,
        caption=f"🖼 {prompt}",
    )


async def ask_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None or update.effective_chat is None:
        return
    question = " ".join(context.args).strip() if context.args else ""
    if not question:
        await update.message.reply_text(
            "Напишите вопрос после команды.\nНапример: `/ask Что такое квантовые вычисления?`",
            parse_mode=ParseMode.MARKDOWN,
        )
        return
    chat_id = update.effective_chat.id
    await update.message.reply_chat_action(ChatAction.TYPING)
    answer = await ask_openai(question, chat_id=chat_id)
    await send_answer(update, answer)


async def inline_query(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.inline_query is None:
        return
    query = update.inline_query.query.strip()
    if not query:
        await update.inline_query.answer(
            results=[
                InlineQueryResultArticle(
                    id=str(uuid4()),
                    title="Задайте вопрос!",
                    description="Напишите вопрос после @Username бота",
                    input_message_content=InputTextMessageContent(
                        "Напишите вопрос после имени бота."
                    ),
                )
            ],
            cache_time=0,
        )
        return

    answer = await ask_openai(query)
    if not answer:
        answer = "Не удалось получить ответ."

    await update.inline_query.answer(
        results=[
            InlineQueryResultArticle(
                id=str(uuid4()),
                title="AI Ответ",
                description=answer[:100] + ("..." if len(answer) > 100 else ""),
                input_message_content=InputTextMessageContent(
                    f"❓ *{query}*\n\n{answer}",
                    parse_mode=ParseMode.MARKDOWN,
                ),
            )
        ],
        cache_time=0,
    )


async def reset_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None or update.effective_chat is None:
        return
    clear_history(update.effective_chat.id)
    keyboard = [
        ["💬 Chat", "🎨 Image"],
        ["📊 Stats", "🆔 ID"],
        ["🕒 Time", "ℹ About"],
        ["🗑 Reset", "❓ Help"],
    ]
    reply_markup = ReplyKeyboardMarkup(keyboard, resize_keyboard=True)
    await update.message.reply_text(
        "🗑 История диалога очищена. Начинаем с чистого листа!"
    )


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None or update.effective_chat is None:
        return
    clear_history(update.effective_chat.id)
    keyboard = [
        ["💬 Chat", "🎨 Image"],
        ["📊 Stats", "🆔 ID"],
        ["🕒 Time", "🗑 Reset"],
    ]
    reply_markup = ReplyKeyboardMarkup(keyboard, resize_keyboard=True)
    await update.message.reply_text(
        "👋 Привет! Я AI-бот на базе GPT.\n\n"
        "Я помню контекст нашего разговора.\n\n"
        "Что умею:\n\n"
        "• 💬 Отвечаю на любые вопросы — просто напишите\n"
        "• 🎙 Голосовые сообщения — расшифрую и отвечу\n"
        "• 🖼 Фото — опишу и отвечу на вопросы о них\n"
        "• 🎨 /image описание — нарисую картинку по описанию\n"
        "• /ask вопрос — вопрос командой\n"
        "• /reset — сбросить историю диалога\n"
        f"• @{context.bot.username} вопрос — inline в любом чате\n\n"
        "Попробуйте прямо сейчас!",
    )


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return
    await update.message.reply_text(
        "🤖 Справка:\n\n"
        "• Текст — просто напишите любой вопрос\n"
        "• 🎙 Голосовое — расшифрую и отвечу\n"
        "• 🖼 Фото — опишу картинку, или задайте вопрос в подписи\n"
        "• 🎨 /image описание — генерация изображения\n"
        "• /ask вопрос — задать вопрос командой\n"
        "• /reset — очистить историю диалога\n"
        f"• @{context.bot.username} вопрос — inline-режим\n\n"
        "Примеры:\n"
        "• Расскажи про чёрные дыры\n"
        "• /image кот-астронавт на луне, реализм\n"
        "• [фото еды] — Сколько здесь калорий?\n"
        "• [фото кода] — Найди ошибки в коде",
    )


async def ping(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return
    await update.message.reply_text("🏓 Pong! Бот работает.")


async def get_id(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if (
        update.message is None
        or update.effective_user is None
        or update.effective_chat is None
    ):
        return
    user_id = update.effective_user.id
    chat_id = update.effective_chat.id
    text = f"🆔 Ваш ID: {user_id}\n💬 ID чата: {chat_id}"
    await update.message.reply_text(text)


async def time_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return
    now = datetime.now().strftime("%H:%M:%S")
    await update.message.reply_text(f"🕒 Время сервера:\n{now}")


async def stats(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return
    text = (
        f"📊 Статистика бота\n\n"
        f"💬 Сообщений: {messages_count}\n"
        f"🎨 Изображений: {images_count}\n"
        f"🎙 Голосовых: {voice_count}\n"
        f"👥 Пользователей: {len(users)}\n\n"
        f"🤖 Бот работает нормально"
    )
    await update.message.reply_text(text)


async def about(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return
    text = (
        "🤖 AI Telegram Bot\n\n"
        "⚡ GPT Powered\n"
        "🎨 Генерация изображений\n"
        "🎙 Голосовые сообщения\n"
        "🖼 Анализ фото\n"
        "💬 AI чат\n"
        "🚀 Hosted on Replit"
    )
    keyboard = [[InlineKeyboardButton("🌐 OpenAI", url="https://openai.com")]]
    reply_markup = InlineKeyboardMarkup(keyboard)
    await update.message.reply_text(text, reply_markup=reply_markup)


async def daily(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None or update.effective_user is None:
        return
    users_data = load_users()
    user_id = str(update.effective_user.id)
    username = update.effective_user.first_name
    if user_id not in users_data:
        users_data[user_id] = {"name": username, "xp": 0, "coins": 100, "level": 1}
    reward = random.randint(50, 200)
    users_data[user_id]["coins"] += reward
    save_users(users_data)
    await update.message.reply_text(f"💰 Ты получил {reward} монет!")


async def joke(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return

    answer = await ask_openai("Расскажи смешную короткую шутку")

    await update.message.reply_text(answer)


async def nickname(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return

    theme = " ".join(context.args)

    if not theme:
        theme = "gaming"

    answer = await ask_openai(f"Придумай 10 крутых никнеймов для темы: {theme}")

    await update.message.reply_text(answer)


async def fact(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return

    answer = await ask_openai("Расскажи один очень интересный факт")

    await update.message.reply_text(answer)


async def roast(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return

    text = " ".join(context.args)

    if not text:
        await update.message.reply_text("Пример:\n/roast programmer")
        return

    answer = await ask_openai(f"Сделай смешной roast: {text}")

    await update.message.reply_text(answer)


async def story(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return

    theme = " ".join(context.args)

    if not theme:
        await update.message.reply_text("Пример:\n/story dragons")
        return

    answer = await ask_openai(f"Придумай короткую интересную историю про {theme}")

    await update.message.reply_text(answer)


async def emoji(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return

    text = " ".join(context.args)

    if not text:
        await update.message.reply_text("Пример:\n/emoji cat")
        return

    answer = await ask_openai(f"Подбери лучшие эмодзи для: {text}")

    await update.message.reply_text(answer)


async def password(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return

    chars = string.ascii_letters + string.digits + "!@#$%"

    password = "".join(random.choice(chars) for _ in range(16))

    await update.message.reply_text(f"🔐 Пароль:\n`{password}`", parse_mode="Markdown")


async def coinflip(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return

    result = random.choice(["🪙 Орёл", "🪙 Решка"])
    await update.message.reply_text(result)


async def dice(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return

    number = random.randint(1, 6)
    await update.message.reply_text(f"🎲 Выпало число: {number}")


async def joke(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return

    answer = await ask_openai("Придумай смешную короткую шутку")
    await update.message.reply_text(answer)


async def fact(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return

    answer = await ask_openai("Расскажи интересный удивительный факт")
    await update.message.reply_text(answer)


async def password(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return

    chars = string.ascii_letters + string.digits
    password = "".join(random.choice(chars) for _ in range(12))

    await update.message.reply_text(
        f"🔐 Пароль:\n`{password}`", parse_mode=ParseMode.MARKDOWN
    )


async def quote(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return

    answer = await ask_openai("Напиши мощную мотивационную цитату")
    await update.message.reply_text(answer)


async def hack(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return

    msg = await update.message.reply_text("💻 Начинаю взлом...")

    await asyncio.sleep(1)
    await msg.edit_text("📡 Поиск цели...")

    await asyncio.sleep(1)
    await msg.edit_text("🔓 Взламываю сервер...")

    await asyncio.sleep(1)
    await msg.edit_text("📂 Скачиваю данные...")

    await asyncio.sleep(1)
    await msg.edit_text("✅ Взлом завершён (это шутка)")


async def meme(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return

    answer = await ask_openai("Придумай смешной мем текст")
    await update.message.reply_text(answer)


async def anime(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return

    answer = await ask_openai("Посоветуй топовое аниме с описанием")
    await update.message.reply_text(answer)


async def aura(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if update.message is None:
            return

        aura_level = random.randint(1, 1000)

        await update.message.reply_text(
            f"😎 Уровень ауры: {aura_level}"
        )


async def iq(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if update.message is None:
            return

        iq_score = random.randint(60, 200)

        await update.message.reply_text(
            f"🧠 Ваш IQ: {iq_score}"
        )


async def rizz(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if update.message is None:
            return

        answer = await ask_openai(
            "Придумай очень крутую флирт фразу"
        )

        await update.message.reply_text(answer)


async def roast(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if update.message is None:
            return

        target = " ".join(context.args)

        if not target:
            target = "программист"

        answer = await ask_openai(
            f"Сделай смешной roast про {target}"
        )

        await update.message.reply_text(answer)


async def terminal(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return

    msg = await update.message.reply_text("🖥 booting terminal...")

    await asyncio.sleep(1)
    await msg.edit_text("⚡ connecting to server...")

    await asyncio.sleep(1)
    await msg.edit_text("📂 accessing files...")

    await asyncio.sleep(1)
    await msg.edit_text("🔓 access granted")



async def nickname(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return

    theme = " ".join(context.args)

    if not theme:
        theme = "gaming"

    answer = await ask_openai(
        f"Придумай 10 крутых никнеймов для темы: {theme}"
    )

    await update.message.reply_text(answer)


async def explain(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return

    text = " ".join(context.args)

    if not text:
        await update.message.reply_text(
            "Пример:\n/explain квантовая физика"
        )
        return

    answer = await ask_openai(
        f"Объясни простыми словами: {text}"
    )

    await update.message.reply_text(answer)


async def rewrite(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return

    text = " ".join(context.args)

    if not text:
        await update.message.reply_text(
            "Пример:\n/rewrite привет как дела"
        )
        return

    answer = await ask_openai(
        f"Сделай этот текст красивее и умнее:\n{text}"
    )

    await update.message.reply_text(answer)


async def terminal(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return

    msg = await update.message.reply_text("🖥 booting terminal...")

    await asyncio.sleep(1)
    await msg.edit_text("⚡ connecting to server...")

    await asyncio.sleep(1)
    await msg.edit_text("📂 accessing files...")

    await asyncio.sleep(1)
    await msg.edit_text("🔓 access granted")


async def casino(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return

    roll = random.randint(1, 100)

    if roll > 50:
        result = "🎰 JACKPOT! Ты выиграл!"
    else:
        result = "💸 Ты проиграл"

    await update.message.reply_text(result)


async def study(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return

    topic = " ".join(context.args)

    if not topic:
        await update.message.reply_text(
            "Пример:\n/study algebra"
        )
        return

    answer = await ask_openai(
        f"Сделай мини-урок по теме: {topic}"
    )

    await update.message.reply_text(answer)


async def ship(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return

    percent = random.randint(1, 100)

    await update.message.reply_text(
        f"❤️ Совместимость: {percent}%"
    )


async def glitch(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return

    msg = await update.message.reply_text("⚠ system error...")

    await asyncio.sleep(1)
    await msg.edit_text("🟥 glitch detected...")

    await asyncio.sleep(1)
    await msg.edit_text("👾̴̖̰̕͝ ̵̰̫̎S̷̡̈́Ỳ̵̗Ș̴̎T̶͖̽E̷̦͂M̶͍̽ ̸͇̋F̴͖́A̶͔͝I̴̳̎L̴̬̍")

    await asyncio.sleep(1)
    await msg.edit_text("✅ system restored")


async def news(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return

    answer = await ask_openai(
        "Расскажи 3 самые интересные мировые новости кратко"
    )

    await update.message.reply_text(answer)


async def weather(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return

    city = " ".join(context.args)

    if not city:
        await update.message.reply_text(
            "Пример:\n/weather Moscow"
        )
        return

    answer = await ask_openai(
        f"Какая сейчас погода в {city}?"
    )

    await update.message.reply_text(answer)


async def gpt(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return

    text = " ".join(context.args)

    if not text:
        await update.message.reply_text(
            "Пример:\n/gpt расскажи про космос"
        )
        return

    answer = await ask_openai(text)

    await update.message.reply_text(answer)


async def code(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return

    text = " ".join(context.args)

    if not text:
        await update.message.reply_text(
            "Пример:\n/code python калькулятор"
        )
        return

    answer = await ask_openai(
        f"Напиши код:\n{text}"
    )

    await update.message.reply_text(answer)


async def translate(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return

    text = " ".join(context.args)

    if not text:
        await update.message.reply_text(
            "Пример:\n/translate Hello"
        )
        return

    answer = await ask_openai(
        f"Переведи на русский:\n{text}"
    )

    await update.message.reply_text(answer)


async def remind(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return

    await update.message.reply_text(
        "⏰ Напоминания скоро появятся!"
    )


async def crypto(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return

    btc = random.randint(50000, 80000)
    eth = random.randint(2000, 5000)

    await update.message.reply_text(
        f"₿ Bitcoin: ${btc}\n"
        f"Ξ Ethereum: ${eth}"
    )


async def duel(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return

    player = random.randint(1, 100)
    bot = random.randint(1, 100)

    if player > bot:
        result = "🏆 Ты победил!"
    elif bot > player:
        result = "💀 Бот победил!"
    else:
        result = "🤝 Ничья!"

    await update.message.reply_text(
        f"😎 Ты: {player}\n"
        f"🤖 Бот: {bot}\n\n"
        f"{result}"
    )


async def slots(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return

    symbols = ["🍒", "💎", "7️⃣", "🔥"]

    a = random.choice(symbols)
    b = random.choice(symbols)
    c = random.choice(symbols)

    text = f"{a} | {b} | {c}"

    if a == b == c:
        text += "\n\n🎰 JACKPOT!"
    else:
        text += "\n\n💸 Попробуй ещё"

    await update.message.reply_text(text)


async def aura_check(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return

    aura = random.randint(-1000, 1000)

    await update.message.reply_text(
        f"😎 Aura score: {aura}"
    )


async def matrix_rain(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return

    rain = (
        "1 0 1 0 1 1 0\n"
        "0 1 0 0 1 0 1\n"
        "1 1 1 0 0 1 0\n"
        "0 0 1 1 1 0 1"
    )

    await update.message.reply_text(
        f"🟢 MATRIX\n\n{rain}"
    )


async def ai_detect(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return

    text = " ".join(context.args)

    if not text:
        await update.message.reply_text(
            "Пример:\n/detect текст"
        )
        return

    percent = random.randint(1, 100)

    await update.message.reply_text(
        f"🤖 Вероятность AI текста: {percent}%"
    )


async def leaderboard(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return

    text = (
        "🏆 Leaderboard\n\n"
        "1. Alex — 9999 XP\n"
        "2. Neo — 8500 XP\n"
        "3. Cyber — 7200 XP\n"
        "4. Ghost — 6100 XP"
    )

    await update.message.reply_text(text)


async def ai_art(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return

    text = " ".join(context.args)

    if not text:
        await update.message.reply_text(
            "Пример:\n/aiart cyberpunk city"
        )
        return

    await update.message.reply_text(
        f"🎨 Используй:\n/image {text}"
    )


async def brain(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return

    iq = random.randint(1, 999)

    if iq > 700:
        status = "🧠 Сверхразум"
    elif iq > 400:
        status = "😎 Гений"
    else:
        status = "🙂 Нормально"

    await update.message.reply_text(
        f"🧠 Brain Power: {iq}\n{status}"
    )


async def hacker(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return

    msg = await update.message.reply_text("💻 Initializing hack.exe")

    await asyncio.sleep(1)
    await msg.edit_text("📡 Connecting to satellites")

    await asyncio.sleep(1)
    await msg.edit_text("🔓 Bypassing firewall")

    await asyncio.sleep(1)
    await msg.edit_text("📂 Downloading classified files")

    await asyncio.sleep(1)
    await msg.edit_text("✅ Access granted")


async def godmode(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return

    power = random.randint(9000, 999999)

    await update.message.reply_text(
        f"⚡ GOD MODE ACTIVATED\n\nPower level: {power}"
    )


async def cinematic(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return

    prompt = " ".join(context.args)

    if not prompt:
        await update.message.reply_text(
            "Пример:\n/cinematic cyberpunk samurai"
        )
        return

    msg = await update.message.reply_text(
        "🎬 Creating cinematic video..."
    )

    await asyncio.sleep(2)

    video_prompt = await ask_openai(
        f"""
Создай ОЧЕНЬ качественный cinematic video prompt
для AI video generator.

Тема: {prompt}

Сделай как Hollywood movie scene.
Добавь:
- camera movement
- lighting
- atmosphere
- effects
- ultra realistic
- cinematic
"""
    )

    await msg.edit_text(
        f"🎥 CINEMATIC PROMPT\n\n{video_prompt}"
    )


async def error_handler(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    logger.error("Unhandled exception:", exc_info=context.error)


app_web = Flask("")


@app_web.route("/")
def home():
    return "Bot is alive!"


def run_web():
    app_web.run(host="0.0.0.0", port=8080)


def keep_alive():
    t = Thread(target=run_web)
    t.start()


economy = {}


def get_user(user_id):
    if user_id not in economy:
        economy[user_id] = {
            "coins": 100,
            "xp": 0,
            "level": 1,
            "vip": "FREE",
        }

    return economy[user_id]


async def balance(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None or update.effective_user is None:
        return

    user = get_user(update.effective_user.id)

    text = (
        f"💰 Монеты: {user['coins']}\n"
        f"⭐ XP: {user['xp']}\n"
        f"🏆 Уровень: {user['level']}\n"
        f"👑 Статус: {user['vip']}"
    )

    await update.message.reply_text(text)


async def dailycoins(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None or update.effective_user is None:
        return

    user = get_user(update.effective_user.id)

    reward = random.randint(50, 250)

    user["coins"] += reward

    await update.message.reply_text(
        f"💸 Ты получил {reward} монет!"
    )


async def work(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None or update.effective_user is None:
        return

    user = get_user(update.effective_user.id)

    reward = random.randint(10, 100)

    user["coins"] += reward
    user["xp"] += 5

    await update.message.reply_text(
        f"🛠 Работа выполнена\n"
        f"+{reward} монет\n"
        f"+5 XP"
    )


vip_users = set()


async def vip(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None or update.effective_user is None:
        return

    user_id = update.effective_user.id

    if user_id in vip_users:
        text = (
            "💎 VIP статус активен\n\n"
            "🔥 Premium функции доступны"
        )
    else:
        text = (
            "❌ У вас нет VIP\n\n"
            "Купить: /buyvip"
        )

    await update.message.reply_text(text)


async def buyvip(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return

    text = (
        "💎 VIP ПОДПИСКА\n\n"
        "Цена: 5$\n"
        "• Premium AI\n"
        "• Hacker mode\n"
        "• Godmode\n"
        "• Unlimited features\n\n"
        "⚡ Для покупки напишите владельцу"
    )

    await update.message.reply_text(text)


async def premium(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return

    text = (
        "🚀 PREMIUM FEATURES\n\n"
        "• /godmode\n"
        "• /matrix\n"
        "• /hacker\n"
        "• /brain\n"
        "• /aiart\n"
        "• /casino"
    )

    await update.message.reply_text(text)


async def unlock(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return

    await update.message.reply_text(
        "🔒 Эта функция доступна только VIP пользователям"
    )


VIP_PRICE = 100


async def shop(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return

    text = (
        "🛒 VIP SHOP\n\n"
        "👑 VIP статус — 1000 монет\n"
        "⚡ Дает доступ к premium функциям\n\n"
        "Команда:\n/buyvip"
    )

    await update.message.reply_text(text)


async def buyvip(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None or update.effective_user is None:
        return

    user = get_user(update.effective_user.id)

    if user["coins"] < VIP_PRICE:
        await update.message.reply_text(
            "❌ Недостаточно монет"
        )
        return

    user["coins"] -= VIP_PRICE
    user["vip"] = "VIP"

    await update.message.reply_text(
        "👑 VIP успешно куплен!"
    )


async def vipstatus(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None or update.effective_user is None:
        return

    user = get_user(update.effective_user.id)

    await update.message.reply_text(
        f"👑 Ваш статус: {user['vip']}"
    )


# ── Entry point ───────────────────────────────────────────────────────────────


def main() -> None:
    token = os.environ["TELEGRAM_BOT_TOKEN"]
    app = Application.builder().token(token).build()

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("ping", ping))
    app.add_handler(CommandHandler("id", get_id))
    app.add_handler(CommandHandler("time", time_command))
    app.add_handler(CommandHandler("stats", stats))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(CommandHandler("ask", ask_command))
    app.add_handler(CommandHandler("reset", reset_command))
    app.add_handler(CommandHandler("image", image_command))
    app.add_handler(CommandHandler("about", about))
    app.add_handler(CommandHandler("daily", daily))
    app.add_handler(InlineQueryHandler(inline_query))
    app.add_handler(MessageHandler(filters.PHOTO, handle_photo))
    app.add_handler(MessageHandler(filters.VOICE | filters.AUDIO, handle_voice))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    app.add_handler(CommandHandler("joke", joke))
    app.add_handler(CommandHandler("nickname", nickname))
    app.add_handler(CommandHandler("fact", fact))
    app.add_handler(CommandHandler("roast", roast))
    app.add_handler(CommandHandler("story", story))
    app.add_handler(CommandHandler("emoji", emoji))
    app.add_handler(CommandHandler("password", password))
    app.add_handler(CommandHandler("coinflip", coinflip))
    app.add_handler(CommandHandler("dice", dice))
    app.add_handler(CommandHandler("joke", joke))
    app.add_handler(CommandHandler("fact", fact))
    app.add_handler(CommandHandler("password", password))
    app.add_handler(CommandHandler("quote", quote))
    app.add_handler(CommandHandler("hack", hack))
    app.add_handler(CommandHandler("meme", meme))
    app.add_handler(CommandHandler("anime", anime))
    app.add_handler(CommandHandler("aura", aura))
    app.add_handler(CommandHandler("iq", iq))
    app.add_handler(CommandHandler("rizz", rizz))
    app.add_handler(CommandHandler("roast", roast))
    app.add_handler(CommandHandler("explain", explain))
    app.add_handler(CommandHandler("rewrite", rewrite))
    app.add_handler(CommandHandler("terminal", terminal))
    app.add_handler(CommandHandler("casino", casino))
    app.add_handler(CommandHandler("study", study))
    app.add_handler(CommandHandler("ship", ship))
    app.add_handler(CommandHandler("glitch", glitch))
    app.add_handler(CommandHandler("news", news))
    app.add_handler(CommandHandler("weather", weather))
    app.add_handler(CommandHandler("gpt", gpt))
    app.add_handler(CommandHandler("code", code))
    app.add_handler(CommandHandler("translate", translate))
    app.add_handler(CommandHandler("remind", remind))
    app.add_handler(CommandHandler("crypto", crypto))
    app.add_handler(CommandHandler("duel", duel))
    app.add_handler(CommandHandler("slots", slots))
    app.add_handler(CommandHandler("auracheck", aura_check))
    app.add_handler(CommandHandler("matrixrain", matrix_rain))
    app.add_handler(CommandHandler("detect", ai_detect))
    app.add_handler(CommandHandler("leaderboard", leaderboard))
    app.add_handler(CommandHandler("aiart", ai_art))
    app.add_handler(CommandHandler("brain", brain))
    app.add_handler(CommandHandler("hacker", hacker))
    app.add_handler(CommandHandler("godmode", godmode))
    app.add_handler(CommandHandler("vip", vip))
    app.add_handler(CommandHandler("buyvip", buyvip))
    app.add_handler(CommandHandler("premium", premium))
    app.add_handler(CommandHandler("unlock", unlock))
    app.add_handler(CommandHandler("balance", balance))
    app.add_handler(CommandHandler("dailycoins", dailycoins))
    app.add_handler(CommandHandler("work", work))
    app.add_handler(CommandHandler("shop", shop))
    app.add_handler(CommandHandler("buyvip", buyvip))
    app.add_handler(CommandHandler("vipstatus", vipstatus))
    app.add_handler(CommandHandler("cinematic", cinematic))
    app.add_error_handler(error_handler)

    logger.info("Bot is running...")
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    keep_alive()
    main()
