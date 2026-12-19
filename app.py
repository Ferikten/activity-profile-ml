"""Запуск приложения из папки проекта командой python app.py."""
import csv
from io import StringIO
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, Response, render_template, request, send_file

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024

# Ноутбук сохраняет модель и таблицу метрик в папку results.
root = Path(__file__).resolve().parent
results = root / "results"
if not (results / "model.joblib").exists():
    raise SystemExit("Сначала выполните все ячейки Report_N.ipynb.")

model = joblib.load(results / "model.joblib")
metrics = pd.read_csv(results / "metrics.csv", index_col="model")
axes = list(model.feature_names_in_[:12])


@app.get("/")
def home():
    return render_template("index.html", home=True, scores=metrics.loc["ExtraTrees"])


@app.get("/predict")
def form():
    return render_template("index.html", home=False, axes=axes)


@app.get("/example.csv")
def example():
    return send_file(root / "demo_synthetic.csv", as_attachment=True)


@app.errorhandler(413)
def too_big(error):
    return "Размер файла превышает 5 МБ.", 413


@app.post("/predict")
def predict():
    file = request.files.get("file")
    if not file or not file.filename.lower().endswith(".csv"):
        return "Выберите файл CSV.", 400

    # В учебном файле разделитель — доллар. В примере — запятая.
    try:
        text = file.read().decode("utf-8-sig")
        header = text.partition("\n")[0]
        sep = max([",", ";", "$"], key=header.count)
        rows = csv.reader(StringIO(text), delimiter=sep, strict=True)
        columns = next(rows, [])
        if len(set(columns)) != len(columns):
            return "Проверьте повторяющиеся названия столбцов.", 400
        records = [row for row in rows if row]
        if any(len(row) != len(columns) for row in records):
            return "Число полей в строке не совпадает с заголовком.", 400
        data = pd.DataFrame(records, columns=columns)
    except (ValueError, csv.Error):
        return "Проверьте разделители и кодировку UTF-8.", 400

    missing = [col for col in ["subj_id"] + axes if col not in data]
    if missing:
        return "Добавьте столбцы " + ", ".join(missing), 400
    if not 1 <= len(data) <= 10000:
        return "В файле должно быть от 1 до 10 000 измерений.", 400
    if not data["subj_id"].str.fullmatch(r"\w[\w.-]{0,79}").all():
        return "Проверьте коды участников.", 400

    # Отдельные пустые поля заполнит KNN внутри модели.
    try:
        x = data[axes].replace(["", "NA", "NaN", "nan"], np.nan).astype(float)
    except ValueError:
        return "Проверьте числа. Для дробной части используйте точку.", 400
    if x.isna().all(axis=1).any() or np.isinf(x).any().any():
        return "Проверьте измерения. Есть пустые строки или бесконечные значения.", 400

    # Пять дополнительных признаков из раздела 5 ноутбука.
    for sensor in ["lw", "lh", "la", "ra"]:
        a = x[sensor + "_x"]
        b = x[sensor + "_y"]
        c = x[sensor + "_z"]
        x[sensor + "_norm"] = np.sqrt(a**2 + b**2 + c**2)
    x["leg_diff"] = x["la_norm"] - x["ra_norm"]

    try:
        labels = model.predict(x)
    except ValueError:
        return "Проверьте диапазон показаний датчиков.", 400

    answer = pd.DataFrame({"subj_id": data["subj_id"], "predict": labels})
    return Response(answer.to_csv(index=False), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=predictions.csv",
                             "Cache-Control": "no-store"})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050)
