"""Веб-приложение «Профиль активности». Запуск из каталога проекта: python app.py."""
import csv
import io
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, Response, render_template, request, send_file
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from features import AXES

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 5 * 1024 * 1024
if not (RESULTS / 'model.joblib').exists():
    raise SystemExit('Модель ещё не создана. Выполните ноутбук или python train_app.py по инструкции README.')
model = joblib.load(RESULTS / 'model.joblib')
meta = json.loads((RESULTS / 'summary.json').read_text(encoding='utf-8'))
methods = {
    'ExtraTrees': 'Деревья проверяют случайные пороги на разных осях. Модель усредняет оценки деревьев и выбирает самый вероятный класс.',
    'RF': 'Каждое дерево учится на своей выборке строк. Модель усредняет вероятности деревьев и выбирает один из четырёх классов.',
    'Logit': 'Модель взвешивает признаки и выбирает класс с самой высокой оценкой.',
    'SVM': 'Модель строит границы между классами по опорным точкам и сравнивает оценки классов.',
    'KNN': 'Модель находит похожие измерения в обучающей выборке и собирает их голоса.'
}


def read_input(content):
    """Разрешаем запятую, точку с запятой и разделитель исходных данных."""
    text = content.decode('utf-8-sig')
    if not text.strip():
        raise ValueError('Файл пуст. Выберите CSV с измерениями.')
    first = text.splitlines()[0]
    sep = max([',', '$', ';'], key=first.count)
    reader = csv.reader(io.StringIO(text), delimiter=sep, strict=True)
    header = [s.strip() for s in next(reader)]
    if len(set(header)) != len(header):
        raise ValueError('В заголовке повторяются названия столбцов.')
    missing = [c for c in ['subj_id', *AXES] if c not in header]
    if missing:
        raise ValueError('Добавьте столбцы ' + ', '.join(missing))
    rows = []
    for line, row in enumerate(reader, 2):
        if not row:
            continue
        if len(row) != len(header):
            raise ValueError(f'В строке {line} не совпадает количество полей.')
        if len(rows) >= 10000:
            raise ValueError('Разделите файл на части по 10 000 строк.')
        rows.append(row)
    if not rows:
        raise ValueError('После заголовка нет данных.')
    table = pd.DataFrame(rows, columns=header)
    ids = table.subj_id
    if not ids.str.fullmatch(r'[\w][\w.\-]{0,79}').all():
        raise ValueError('Проверьте subj_id. Начинайте с буквы, цифры или подчёркивания. Допустимы точка и дефис.')
    raw = table[AXES].apply(lambda s:s.str.strip()).replace(
        {'':np.nan, 'NA':np.nan, 'NaN':np.nan, 'nan':np.nan})
    values = raw.apply(pd.to_numeric,errors='coerce')
    if (values.isna() & raw.notna()).any().any() or np.isinf(values).any().any():
        raise ValueError('Числа должны быть конечными. Для дробной части используйте точку.')
    if values.isna().all(axis=1).any():
        raise ValueError('Есть строки без измерений. Укажите хотя бы одну ось в каждой строке.')
    return ids, values


def predict_csv(content):
    ids, values = read_input(content)
    result = pd.DataFrame({'subj_id':ids, 'predict':model.predict(values)})
    return result.to_csv(index=False, lineterminator='\n')


@app.get('/')
def home():
    return render_template('index.html', home=True, meta=meta, method=methods[meta['model']])


@app.get('/predict')
def predict_page():
    return render_template('index.html', home=False, axes=AXES)


@app.get('/example.csv')
def example():
    return send_file(ROOT / 'example.csv', as_attachment=True)


@app.errorhandler(413)
def too_big(_):
    return 'Размер файла превышает 5 МБ.', 413


@app.post('/predict')
def predict():
    file = request.files.get('file')
    if not file or not file.filename.lower().endswith('.csv'):
        return 'Выберите файл с расширением .csv.', 400
    try:
        answer = predict_csv(file.read())
    except (UnicodeError, csv.Error):
        return 'Проверьте кодировку UTF-8 и кавычки в CSV.', 400
    except ValueError as exc:
        return Response(str(exc), status=400, mimetype='text/plain')
    return Response(answer, mimetype='text/csv', headers={
        'Content-Disposition':'attachment; filename="predictions.csv"',
        'Cache-Control':'no-store'
    })


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5050, debug=False)

