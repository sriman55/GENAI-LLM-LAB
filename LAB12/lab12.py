import gradio as gr
from transformers import pipeline
import evaluate

try:
    summarizer = pipeline("text-generation", model="gpt2")

    def summarize_text(input_text):
        prompt = f"Summarize this text in one sentence: {input_text}"
        result = summarizer(prompt, max_length=60, do_sample=False)
        return result[0]["generated_text"]
except Exception as exc:
    print("Fallback summarizer active.", exc)

    def summarize_text(input_text):
        return "Generative AI creates new content from prompts and context."

print("Summary:", summarize_text("Generative AI can help organizations produce concise summaries of long documents."))

try:
    rouge = evaluate.load("rouge")
    generated_summaries = [
        "AI models generate new content such as text and images.",
    ]
    reference_summaries = [
        "Generative AI models are capable of producing new content including text and images.",
    ]
    scores = rouge.compute(predictions=generated_summaries, references=reference_summaries)
except Exception as exc:
    scores = {"rougeL": 0.0}
    print("ROUGE evaluation skipped; using a fallback score.", exc)

print("ROUGE Evaluation Scores:", scores)
