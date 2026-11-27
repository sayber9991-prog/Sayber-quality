import asyncio
import io
import logging
import os
import numpy as np
import onnxruntime as ort
from PIL import Image
from aiogram import Bot, Dispatcher, F, types
from aiogram.filters import CommandStart

BOT_TOKEN = os.getenv("BOT_TOKEN", "9085407884:AAH_e6j9ELARJ-1qts71r2WbOaltNdLbzL8")
MODEL_PATH = "2x_Adore_renarchi_fp32.onnx"

logging.basicConfig(level=logging.INFO)
bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()

providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
session = ort.InferenceSession(MODEL_PATH, providers=providers)
input_name = next(iter(session.get_inputs())).name
print("✅ Модель загружена! Процессоры:", session.get_providers())


def upscale_image(image_bytes: bytes) -> bytes:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    max_side = 1500
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)

    arr = np.array(img).astype(np.float32) / 255.0
    h, w, _ = arr.shape

    # Выравниваем высоту и ширину до кратности 16 (иначе UpCunet падает на нечетных размерах)
    mod = 16
    pad_h = (mod - h % mod) % mod
    pad_w = (mod - w % mod) % mod
    if pad_h > 0 or pad_w > 0:
        arr = np.pad(arr, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")

    arr = np.transpose(arr, (2, 0, 1))
    arr = np.expand_dims(arr, axis=0)

    output = next(iter(session.run(None, {input_name: arr})))

    output = np.squeeze(output, axis=0)
    output = np.clip(output, 0.0, 1.0)
    output = np.transpose(output, (1, 2, 0))

    # Обрезаем лишние пиксели, добавленные для кратности 16 (с учетом масштаба 2x)
    output = output[: h * 2, : w * 2, :]

    output = (output * 255.0).round().astype(np.uint8)
    out_img = Image.fromarray(output)
    out_buffer = io.BytesIO()
    out_img.save(out_buffer, format="PNG")
    return out_buffer.getvalue()


@dp.message(CommandStart())
async def cmd_start(message: types.Message):
    await message.answer("Привет! Скинь фото или картинку файлом — улучшу качество в 2 раза.")


@dp.message(F.photo)
async def handle_photo(message: types.Message):
    wait_msg = await message.answer("⏳ Улучшаю качество...")
    try:
        photo = message.photo[-1]
        file_info = await bot.get_file(photo.file_id)
        downloaded = await bot.download_file(file_info.file_path)
        result_bytes = await asyncio.to_thread(upscale_image, downloaded.read())
        doc = types.BufferedInputFile(result_bytes, filename="upscaled_2x.png")
        await message.answer_document(doc, caption="✨ Готово! (2x Adore)")
    except Exception as e:
        await message.answer(f"❌ Ошибка: {e}")
    finally:
        await wait_msg.delete()


@dp.message(F.document & F.document.mime_type.startswith("image/"))
async def handle_document(message: types.Message):
    wait_msg = await message.answer("⏳ Обрабатываю файл...")
    try:
        file_info = await bot.get_file(message.document.file_id)
        downloaded = await bot.download_file(file_info.file_path)
        result_bytes = await asyncio.to_thread(upscale_image, downloaded.read())
        doc = types.BufferedInputFile(result_bytes, filename="upscaled_2x.png")
        await message.answer_document(doc, caption="✨ Готово! (2x Adore)")
    except Exception as e:
        await message.answer(f"❌ Ошибка: {e}")
    finally:
        await wait_msg.delete()


async def main():
    print("🚀 Бот запущен!")
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
