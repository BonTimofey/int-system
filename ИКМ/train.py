from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('books.csv')

# признаки
X = ["num_pages", "ratings_count", "text_reviews_count"]

# целевая переменная
Y = "average_rating"

X_selected = df[X]
Y_selected = df[Y]

X_train, X_test, y_train, y_test = train_test_split(
    X_selected,
    Y_selected,
    test_size=0.3,
    random_state=42
)

scaler = StandardScaler()

X_train_scaled = pd.DataFrame(
    scaler.fit_transform(X_train),
    columns=X_train.columns
)

X_test_scaled = pd.DataFrame(
    scaler.transform(X_test),
    columns=X_test.columns
)

# простая модель на 2 признаках
def stupid_model(row):
    if row["ratings_count"] > 10000:

        rating = round(
            4.0 + row["text_reviews_count"] / row["ratings_count"] * 10,
            2
        )

        if rating > 5:
            return 5

        return rating

    elif row["ratings_count"] != 0:

        rating = round(
            3.5 + row["text_reviews_count"] / row["ratings_count"] * 10,
            2
        )

        if rating > 5:
            return 5

        return rating

    else:
        return 3.5


# предсказания простой модели
stupid_predictions = X_test.apply(stupid_model, axis=1)

print("SIMPLE MODEL")
print(stupid_predictions.sort_index().head())

mae_stupid = mean_absolute_error(y_test, stupid_predictions)
mse_stupid = mean_squared_error(y_test, stupid_predictions)
r2_stupid = r2_score(y_test, stupid_predictions)

print("\nSIMPLE MODEL METRICS")

print(f"MAE: {mae_stupid:.4f}")
print(f"MSE: {mse_stupid:.4f}")
print(f"R2 : {r2_stupid:.4f}")


lr = LinearRegression()

lr.fit(X_train_scaled, y_train)

y_pred_lr = lr.predict(X_test_scaled)

mae = mean_absolute_error(y_test, y_pred_lr)
mse = mean_squared_error(y_test, y_pred_lr)
r2 = r2_score(y_test, y_pred_lr)

print("\nLINEAR REGRESSION")

print(f"MAE: {mae:.4f}")
print(f"MSE: {mse:.4f}")
print(f"R2 : {r2:.4f}")

kf = KFold(
    n_splits=10,
    shuffle=True,
    random_state=42
)

mae_scores = []

print("\nCROSS VALIDATION")

for train_index, test_index in kf.split(X_selected):

    X_train_cv = X_selected.iloc[train_index]
    X_test_cv = X_selected.iloc[test_index]
    y_train_cv = Y_selected.iloc[train_index]
    y_test_cv = Y_selected.iloc[test_index]

    scaler_cv = StandardScaler()

    X_train_cv_scaled = scaler_cv.fit_transform(X_train_cv)
    X_test_cv_scaled = scaler_cv.transform(X_test_cv)

    lr_cv = LinearRegression()
    lr_cv.fit(X_train_cv_scaled, y_train_cv)
    predictions = lr_cv.predict(X_test_cv_scaled)

    mae_cv = mean_absolute_error(y_test_cv, predictions)
    mae_scores.append(mae_cv)

    print(f"Fold MAE: {mae_cv:.4f}")

# средняя ошибка
mean_mae = np.mean(mae_scores)

print(f"\nMean CV MAE: {mean_mae:.4f}")

# график ошибок
errors = np.abs(y_test - y_pred_lr)

plt.figure(figsize=(12, 6))

plt.plot(errors.values)

plt.title("Абсолютная ошибка линейной регрессии")
plt.xlabel("Индекс книги")
plt.ylabel("Абсолютная ошибка")

plt.grid(True)

plt.show()

# ошибки простой модели
stupid_errors = np.abs(y_test - stupid_predictions)

plt.figure(figsize=(12, 6))

plt.plot(stupid_errors.values)

plt.title("Абсолютная ошибка простой модели")
plt.xlabel("Индекс книги")
plt.ylabel("Абсолютная ошибка")

plt.grid(True)

plt.show()

# сравнение
plt.figure(figsize=(8, 8))

plt.scatter(y_test, y_pred_lr)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()]
)


plt.title("Предсказания линейной регрессии")
plt.xlabel("Реальный рейтинг")
plt.ylabel("Предсказанный")

plt.grid(True)

plt.show()

plt.figure(figsize=(8, 8))

# тупой
plt.scatter(y_test, stupid_predictions)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()]
)


plt.title("Предсказания простой модели")
plt.xlabel("Предсказание рейтинга")
plt.ylabel("Реальный рейтинг")

plt.grid(True)

plt.show()

# сравнение
print("\nСравнение моделей")

print(f"Простая MAE: {mae_stupid:.4f}")
print(f"Линейная регрессия MAE: {mae:.4f}")

# выбираем лучшую модель
if mae < mae_stupid:

    best_model_name = "Линейная регрессия"
    best_model = lr
    best_predictions = y_pred_lr
    best_mae = mae

else:

    best_model_name = "Простая модель"
    best_model = stupid_model
    best_predictions = stupid_predictions
    best_mae = mae_stupid

print(f"\nЛучшая модель: {best_model_name}")

final_mae = mean_absolute_error(y_test, best_predictions)
final_mse = mean_squared_error(y_test, best_predictions)
final_r2 = r2_score(y_test, best_predictions)

print("\nПоследний тест")

print(f"MAE: {final_mae:.4f}")
print(f"MSE: {final_mse:.4f}")
print(f"R2 : {final_r2:.4f}")


with open("best_model.pkl", "wb") as f:
    pickle.dump(best_model, f)

with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("\nМодель сохранена в best_model.pkl")
print("Скейл сохранен в scaler.pkl")

print("\nОтчёт")

print(
    f"Лучшая модель — {best_model_name}"
)

print(
    f"Её ключевая метрика MAE на новых данных — {final_mae:.4f}"
)

print(
    "Чаще всего модель ошибается на книгах с аномально большим количеством страниц, оценок или отзывов."
)
