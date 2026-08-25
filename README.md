# 🚀 Gen AI & LLM Lab Experiments

Welcome to the **Generative AI and Large Language Models (LLM) Lab Repository**. This repository contains a comprehensive collection of 12 hands-on laboratory experiments demonstrating the capabilities, implementation, and deployment of various Generative AI models. 

These experiments progress from basic text generation to advanced multimodal applications, fine-tuning, and model deployment using the Hugging Face ecosystem, PyTorch, and other modern AI libraries.

---

## 📂 Laboratory Breakdown

### Part 1: Fundamentals of Natural Language Processing (NLP)
* **[LAB 1: Introduction to Text Generation](./LAB1)**
  * Getting started with the Hugging Face `pipeline`.
  * Basic text generation using the `gpt2` model.
* **[LAB 2: Advanced Text Generation](./LAB2)**
  * Deep dive into generation parameters (temperature, top-k, top-p) using `gpt2`.
* **[LAB 3: Causal Language Modeling Deep Dive](./LAB3)**
  * Moving beyond pipelines: Working directly with `AutoModelForCausalLM` and `AutoTokenizer`.

### Part 2: Task-Specific NLP Applications
* **[LAB 4: Summarization and Question Answering](./LAB4)**
  * Abstractive summarization using `google/flan-t5-small`.
  * Extractive Question Answering using `distilbert-base-cased-distilled-squad`.
* **[LAB 5: Sentiment Analysis & Zero-Shot Classification](./LAB5)**
  * Text classification pipelines.
  * Flexible zero-shot classification using `facebook/bart-large-mnli`.

### Part 3: Retrieval & Advanced Architectures
* **[LAB 6: Semantic Search & RAG (Retrieval-Augmented Generation)](./LAB6)**
  * Building vector embeddings using `SentenceTransformers`.
  * Implementing efficient similarity search with `faiss`.
  * Augmenting LLM generation (`flan-t5`) with retrieved context.
* **[LAB 7: Custom LLM Implementations](./LAB7)**
  * Advanced Causal LM techniques and custom generation scripts.

### Part 4: Multimodal & Computer Vision AI
* **[LAB 8: Text-to-Image Generation](./LAB8)**
  * Creating AI art using the `StableDiffusionPipeline` and PyTorch.
* **[LAB 9: Vision-Language Models (VQA & Captioning)](./LAB9)**
  * Image captioning and Visual Question Answering using the `BLIP` model.

### Part 5: Model Training, Chaining, and Deployment
* **[LAB 10: Model Fine-Tuning](./LAB10)**
  * Fine-tuning `distilbert` for sequence classification on the IMDB dataset using the Hugging Face `Trainer` API.
* **[LAB 11: Multimodal AI Pipelines](./LAB11)**
  * Chaining models together! 
  * Generating text (`flan-t5`), using it to generate an image (Stable Diffusion), and converting text to speech using `gTTS`.
* **[LAB 12: Deployment & Evaluation](./LAB12)**
  * Building interactive web UIs for AI models using **Gradio**.
  * Evaluating model outputs using the `evaluate` library.

---

## 🛠️ Technology Stack
- **Hugging Face Transformers & Diffusers** (Pipelines, Tokenizers, Models)
- **PyTorch** (Deep Learning Backend)
- **Faiss** (Vector Search / RAG)
- **Gradio** (Web UI Deployment)
- **Datasets & Evaluate** (Training & Metrics)
- **gTTS** (Google Text-to-Speech)

## ⚙️ Setup & Installation
1. Clone the repository:
   ```bash
   git clone https://github.com/Priyadharsan-85/GEN-AI-AND-LLM-LAB.git
   cd GEN-AI-AND-LLM-LAB
   ```
2. Install the required dependencies:
   ```bash
   pip install torch transformers diffusers sentence-transformers faiss-cpu gradio datasets evaluate gtts
   ```
*(Note: Some labs involving Stable Diffusion or model training will benefit significantly from a CUDA-enabled GPU).*

---
*Created as part of a comprehensive curriculum for learning Applied Generative AI.*
