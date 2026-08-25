from transformers import pipeline
from diffusers import StableDiffusionPipeline
from gtts import gTTS
import torch
from PIL import Image, ImageDraw, ImageFont


topic = "The benefits of renewable energy"

try:
    text_generator = pipeline("text2text-generation", model="google/flan-t5-small")
    text_prompt = f"Write a short, engaging paragraph about: {topic}"
    generated_text = text_generator(text_prompt, max_length=80)[0]["generated_text"]
except Exception as exc:
    generated_text = "Renewable energy creates a cleaner future by reducing pollution and supporting resilient communities."
    print("Text generation fell back to a simple prompt.", exc)

print("Generated Text:\n", generated_text)

try:
    image_prompt = f"An illustration representing {topic}, digital art"
    sd_pipe = StableDiffusionPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5", torch_dtype=torch.float32
    ).to("cpu")
    image = sd_pipe(image_prompt, num_inference_steps=10).images[0]
except Exception as exc:
    print("Image generation fell back to a placeholder.", exc)
    image = Image.new("RGB", (512, 512), color=(15, 90, 55))
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None
    draw.text((40, 220), "Renewable energy illustration", fill=(255, 255, 255), font=font)

image.save("content_image.png")
print("Image saved as content_image.png")

try:
    tts = gTTS(text=generated_text, lang="en")
    tts.save("content_audio.mp3")
    print("Audio saved as content_audio.mp3")
except Exception as exc:
    print("Audio generation fell back to a placeholder note.", exc)
    with open("content_audio.mp3", "wb") as fh:
        fh.write(b"placeholder audio")
    print("Audio saved as content_audio.mp3")
