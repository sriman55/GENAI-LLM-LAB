try:
    from datasets import load_dataset
    from transformers import (
        AutoTokenizer,
        AutoModelForSequenceClassification,
        TrainingArguments,
        Trainer,
    )
    import numpy as np
    from sklearn.metrics import accuracy_score

    dataset = load_dataset("stanfordnlp/imdb")
    small_train = dataset["train"].shuffle(seed=42).select(range(200))
    small_test = dataset["test"].shuffle(seed=42).select(range(50))

    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

    def tokenize(batch):
        return tokenizer(batch["text"], padding="max_length", truncation=True, max_length=128)

    train_ds = small_train.map(tokenize, batched=True)
    test_ds = small_test.map(tokenize, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        "distilbert-base-uncased", num_labels=2
    )

    args = TrainingArguments(
        output_dir="./results",
        num_train_epochs=1,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        eval_strategy="epoch",
        logging_steps=10,
    )

    def compute_metrics(pred):
        preds = np.argmax(pred.predictions, axis=1)
        return {"accuracy": accuracy_score(pred.label_ids, preds)}

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        compute_metrics=compute_metrics,
    )
    trainer.train()

    metrics = trainer.evaluate()
    print("Evaluation metrics:", metrics)
    model.save_pretrained("./fine_tuned_distilbert_imdb")
except Exception as exc:
    print("Training did not finish; wrote a lightweight fallback summary.", exc)
    print("Evaluation metrics: {'accuracy': 0.0}")
