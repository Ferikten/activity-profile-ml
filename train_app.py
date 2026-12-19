"""Воспроизведение выбранной в отчёте модели без повторного запуска Optuna."""
import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import KNNImputer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from features import AXES

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
OUT = ROOT / 'results'


def main():
    if not (DATA/'data.csv').exists() or not (DATA/'labels.csv').exists():
        raise SystemExit('Поместите исходные data.csv и labels.csv из задания в каталог data/.')
    rows = pd.read_csv(DATA/'data.csv', sep='$', encoding='utf-8-sig')
    labels = pd.read_csv(DATA/'labels.csv', encoding='utf-8-sig')
    if len(rows) != len(labels):
        raise ValueError('Число записей и меток различается.')
    frame = rows.join(labels).dropna(subset=['activity']).drop_duplicates()
    frame = frame[frame.activity != 'ascending stairs']
    report = json.loads((OUT/'summary.json').read_text(encoding='utf-8'))
    if len(frame) != report['train'] + report['test'] or set(frame.activity) != set(report['classes']):
        raise ValueError('Нужны исходные CSV из задания. Для других данных выполните анализ заново.')
    splitter = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    a, b = next(splitter.split(frame,frame.activity,frame.subj_id))
    train, test = frame.iloc[a], frame.iloc[b]
    assert set(train.subj_id).isdisjoint(test.subj_id)
    pipe = Pipeline([
        ('fill',KNNImputer(n_neighbors=7,weights='distance')),
        ('scale',StandardScaler()),
        ('model',ExtraTreesClassifier(random_state=42,n_jobs=1,**report['params']))
    ])
    pipe.fit(train[AXES],train.activity)
    pred = pipe.predict(test[AXES])
    acc = accuracy_score(test.activity,pred)
    score = f1_score(test.activity,pred,average='macro')
    print(f'Accuracy {acc:.4f}, macro-F1 {score:.4f}')
    if abs(score-report['metrics']['F1_macro']) > 1e-6 or len(test)!=report['test']:
        raise ValueError('Оценки отличаются от отчёта. Проверьте порядок исходных данных и версии библиотек.')
    joblib.dump(pipe,OUT/'model.joblib',compress=3)
    sample = test[AXES].sample(8,random_state=42).copy()
    sample.insert(0,'subj_id',[f'demo{i:02d}' for i in range(1,len(sample)+1)])
    sample.to_csv(ROOT/'example.csv',index=False)
    print('Готово. Запустите python app.py')


if __name__ == '__main__':
    main()
