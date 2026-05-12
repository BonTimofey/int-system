import gradio as gr
import pickle
import pandas as pd
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model_path = os.path.join(BASE_DIR, "best_model.pkl")
scaler_path = os.path.join(BASE_DIR, "scaler.pkl")

with open(model_path, "rb") as f:
    model = pickle.load(f)

with open(scaler_path, "rb") as f:
    scaler = pickle.load(f)

def predict_rating(num_pages, ratings_count, text_reviews_count):
    if text_reviews_count > ratings_count:
        return "Количество текстовых отзывов не может быть больше количества оценок."

    input_data = pd.DataFrame({
        "num_pages": [num_pages],
        "ratings_count": [ratings_count],
        "text_reviews_count": [text_reviews_count]
    })

    input_scaled = pd.DataFrame(
        scaler.transform(input_data),
        columns=input_data.columns
    )

    prediction = model.predict(input_scaled)[0]

    prediction = np.clip(prediction, 1, 5)

    return round(prediction, 2)

iface = gr.Interface(
    fn=predict_rating,
    inputs=[
        gr.Number(label="Количество страниц (num_pages)", minimum=0, precision=0, value=300),
        gr.Number(label="Количество оценок (ratings_count)", minimum=0, precision=0, value=5000),
        gr.Number(label="Количество отзывов (text_reviews_count)", minimum=0, precision=0, value=100)
    ],
    outputs=gr.Textbox(label="Предсказанный рейтинг", lines=1),
    title="Предсказание рейтинга книги",
    description="Введите характеристики книги, чтобы получить предсказанный средний рейтинг (от 1 до 5)"
)

if __name__ == "__main__":
    iface.launch(share=False, server_port=7860)
