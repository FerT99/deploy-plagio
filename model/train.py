import csv
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import sklearn
from joblib import dump
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

import features as F

CSV_PATH = ROOT / "data" / "CodePlag.csv"
MODEL_PATH = ROOT / "model" / "plagio-v1.joblib"
LANGUAGE, DATASET, N_PAIRS, SEED = "cpp", None, 10000, 42
COLS = ["code_a", "code_b", "label", "language", "dataset"]


def bloques_csv_robusto(size=2000):
    csv.field_size_limit(2**31 - 1)
    with open(CSV_PATH, newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f)
        header = next(reader)
        idx = [header.index(c) for c in COLS]
        rows = []
        for r in reader:
            if len(r) != len(header):
                continue
            rows.append([r[i] for i in idx])
            if len(rows) == size:
                yield pd.DataFrame(rows, columns=COLS)
                rows = []
        if rows:
            yield pd.DataFrame(rows, columns=COLS)


def leer_muestra(engine):
    cap = (N_PAIRS // 2) * 3
    buf, cnt, error = {0: [], 1: []}, {0: 0, 1: 0}, None
    bloques = (pd.read_csv(CSV_PATH, usecols=COLS, chunksize=500) if engine == "c"
               else bloques_csv_robusto())
    try:
        for chunk in bloques:
            chunk = chunk[pd.to_numeric(chunk["label"], errors="coerce").isin([0, 1])].copy()
            chunk["label"] = pd.to_numeric(chunk["label"]).astype(int)
            chunk = chunk[chunk["language"].astype(str).str.lower() == LANGUAGE]
            if DATASET is not None:
                chunk = chunk[chunk["dataset"].astype(str) == DATASET]
            for lab in (0, 1):
                sub = chunk[chunk["label"] == lab]
                if cnt[lab] < cap and len(sub):
                    buf[lab].append(sub)
                    cnt[lab] += len(sub)
            if cnt[0] >= cap and cnt[1] >= cap:
                break
    except Exception as e:
        error = e
    return buf, cnt, error


def cargar():
    buf, cnt, err = leer_muestra("c")
    if err is not None:
        print("El motor C falló; releyendo con el módulo csv:", str(err)[:80])
        buf2, cnt2, err2 = leer_muestra("csv")
        if sum(cnt2.values()) >= sum(cnt.values()):
            buf, cnt, err = buf2, cnt2, err2
        if err is not None:
            print("AVISO: se continúa con una lectura parcial:", str(err)[:80])
    per_class = min(cnt[0], cnt[1], N_PAIRS // 2)
    assert per_class > 0, "No hay pares de ambas clases"
    df = pd.concat([pd.concat(buf[lab]).sample(per_class, random_state=SEED) for lab in (0, 1)],
                   ignore_index=True)
    return df.sample(frac=1, random_state=SEED).reset_index(drop=True)


def construir_matriz(df):
    cache = {}

    def info(code):
        k = F.code_key(code)
        if k not in cache:
            cache[k] = F.ast_info(code)
        return cache[k]

    X = np.array([F.lex_features(a, b) + F.ast_seq_features(info(a), info(b))
                  for a, b in zip(df.code_a, df.code_b)], dtype=float)
    keys_a = df.code_a.map(F.code_key).values
    keys_b = df.code_b.map(F.code_key).values
    ok_keys = [k for k, v in cache.items() if v is not None]
    row = {k: i for i, k in enumerate(ok_keys)}
    j_ok = F.FEATS.index("ast_ok")
    tfidfs = {}
    for feat, campo in F.AST_DOCS.items():
        vec = TfidfVectorizer(analyzer=F.identidad, norm="l2", sublinear_tf=True)
        M = vec.fit_transform([F.doc_de(cache[k], campo) for k in ok_keys])
        tfidfs[feat] = (vec, campo)
        j = F.FEATS.index(feat)
        for i, (ka, kb) in enumerate(zip(keys_a, keys_b)):
            if X[i, j_ok] == 1.0:
                X[i, j] = float(M[row[ka]].multiply(M[row[kb]]).sum())
    return X, tfidfs, keys_a, keys_b


def grupos_sin_fuga(keys_a, keys_b):
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in zip(keys_a, keys_b):
        parent[find(a)] = find(b)
    groups = np.array([find(a) for a in keys_a])
    if pd.Series(groups).value_counts().iloc[0] / len(groups) > 0.2:
        print("Aviso: grupo demasiado grande; se agrupa por code_a (métricas quizá algo optimistas).")
        groups = keys_a
    return groups


if __name__ == "__main__":
    df = cargar()
    print(f"Pares: {len(df)}. Extrayendo características...")
    X, tfidfs, keys_a, keys_b = construir_matriz(df)
    y = df.label.values
    groups = grupos_sin_fuga(keys_a, keys_b)
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(X, y, groups))

    print("Entrenando modelo...")
    clf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=SEED).fit(X[tr], y[tr])
    proba = clf.predict_proba(X[te])[:, 1]
    pred = (proba >= 0.5).astype(int)
    metricas = {"f1": round(float(f1_score(y[te], pred)), 4),
                "accuracy": round(float(accuracy_score(y[te], pred)), 4),
                "auc": round(float(roc_auc_score(y[te], proba)), 4)}
    print(classification_report(y[te], pred, digits=4))
    print(metricas)

    print("Guardando modelo...")
    clf.n_jobs = 1   # al predecir un solo par no conviene paralelizar
    dump({"model": clf, "tfidfs": tfidfs, "feats": F.FEATS, "umbral": 0.5,
          "metricas": metricas, "sklearn": sklearn.__version__}, MODEL_PATH, compress=3)
    print(f"{MODEL_PATH.name}: {MODEL_PATH.stat().st_size / 1e6:.1f} MB")
