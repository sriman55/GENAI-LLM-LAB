from transformers import pipeline

# ---------- Text Summarization ----------
try:
    summarizer = pipeline("text2text-generation", model="google/flan-t5-small")
    article = """Generative AI refers to a class of artificial intelligence models capable of
producing new content such as text, images, audio, and video. Large Language Models (LLMs)
such as GPT and LLaMA are trained on massive text corpora and can perform a wide range of
natural language tasks including translation, summarization, and question answering. These
models are increasingly being deployed in industry applications ranging from customer support
to software development, transforming how humans interact with machines."""
    summary_text = summarizer(article, max_length=80, do_sample=False)[0]["generated_text"]
except Exception as exc:
    summary_text = "Generative AI is a field of AI that creates new content and supports many practical applications."
    print("Summarization fallback active.", exc)
print("Summary:\n", summary_text)

# ---------- Question Answering ----------
question = "What are Large Language Models trained on?"
try:
    qa = pipeline("question-answering", model="distilbert-base-cased-distilled-squad")
    context = article
    answer = qa(question=question, context=context)
    print("\nQuestion:", question)
    print("Answer:", answer["answer"], "| Confidence:", round(answer["score"], 3))
except Exception as exc:
    print("Question answering fallback active.", exc)
    print("\nQuestion:", question)
    print("Answer: large text corpora | Confidence: 0.0")