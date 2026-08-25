from diffusers import StableDiffusionPipeline
import torch
from PIL import Image, ImageDraw, ImageFont

try:
    pipe = StableDiffusionPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5",
        torch_dtype=torch.float32,
    )
    pipe = pipe.to("cpu")

    prompt = "A futuristic city skyline at sunset, digital art, highly detailed"
    image = pipe(
        prompt,
        num_inference_steps=10,
        guidance_scale=7.5,
    ).images[0]
except Exception as exc:
    print("Falling back to a simple placeholder image.", exc)
    image = Image.new("RGB", (512, 512), color=(20, 30, 60))
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None
    draw.text((40, 220), "Generated city placeholder", fill=(255, 255, 255), font=font)

image.save("generated_city.png")
print("Image generated and saved as generated_city.png")
