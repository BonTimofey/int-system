import os
import sys
import unittest
import numbers

sys.path.insert(1, os.path.join(sys.path[0],'..'))
from app import predict_rating, iface

class TestBookRatingApp(unittest.TestCase):

    # проверка работы функции
    def test_prediction_runs(self):

        result = predict_rating(
            num_pages=300,
            ratings_count=5000,
            text_reviews_count=100
        )

        # проверяем что функция вообще отработала
        self.assertIsNotNone(result)

    # проверка формата ответа
    def test_prediction_type(self):

        result = predict_rating(
            num_pages=250,
            ratings_count=1000,
            text_reviews_count=50
        )

        # проверяем что результат — число
        self.assertIsInstance(result, numbers.Number)

    # проверка интерфейса Gradio
    def test_gradio_interface_exists(self):

        # проверяем что интерфейс создан
        self.assertIsNotNone(iface)

        # проверяем что у интерфейса есть launch
        self.assertTrue(hasattr(iface, "launch"))


if __name__ == "__main__":
    unittest.main()
