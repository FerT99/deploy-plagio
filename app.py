import json
import pathlib

import sklearn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from joblib import load
from pydantic import BaseModel, Field

import features as F

BASE = pathlib.Path(__file__).parent
BUNDLE = load(BASE / "model" / "plagio-v1.joblib")
assert BUNDLE["feats"] == F.FEATS, "features.py no coincide con el modelo: vuelve a entrenar"
assert BUNDLE["sklearn"] == sklearn.__version__, "La versión de scikit-learn no es la del entrenamiento"


def leer(nombre, por_defecto):
    ruta = BASE / nombre
    return ruta.read_text(encoding="utf-8") if ruta.exists() else por_defecto


PAGINA = leer("pagina.html", "<h1>Falta pagina.html</h1>")
EJEMPLOS = json.loads(leer("ejemplos.json", "[]"))

app = FastAPI(title="Detección de plagio en C++")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

EJEMPLO_A = """int main() {
    int n, s = 0;
    cin >> n;
    for (int i = 0; i < n; i++) {
        if (i % 2 == 0) s += i;
    }
    cout << s;
}"""
EJEMPLO_B = """int main() {
    int total = 0, limite;
    cin >> limite;
    for (int k = 0; k < limite; k++) {
        if (k % 2 == 0) total += k;
    }
    cout << total;
}"""


class InputData(BaseModel):
    code_a: str = Field(..., min_length=1, max_length=50000, examples=[EJEMPLO_A])
    code_b: str = Field(..., min_length=1, max_length=50000, examples=[EJEMPLO_B])


class Coincidencia(BaseModel):
    estructura: str
    similitud: float
    linea_a: int
    linea_b: int


class OutputData(BaseModel):
    score: float
    plagio: bool
    evidencia: list[Coincidencia]
    aviso: str


@app.get("/")
def health():
    return {"status": "ok", "lenguaje": "cpp", "metricas_prueba": BUNDLE["metricas"],
            "docs": "/docs", "app": "/app"}


@app.get("/app", response_class=HTMLResponse, include_in_schema=False)
def pagina():
    return PAGINA


@app.get("/ejemplos", include_in_schema=False)
def ejemplos():
    return EJEMPLOS


@app.post("/score", response_model=OutputData)
def score(data: InputData):
    # Sin esta validación, dos códigos vacíos (o solo comentarios) saldrían "idénticos"
    if not F.tokenize(data.code_a)[0] or not F.tokenize(data.code_b)[0]:
        raise HTTPException(422, "Alguno de los códigos no tiene instrucciones")
    x, ia, ib = F.vector_par(data.code_a, data.code_b, BUNDLE["tfidfs"])
    p = float(BUNDLE["model"].predict_proba(x)[0, 1])
    return {"score": p,
            "plagio": p >= BUNDLE["umbral"],
            "evidencia": F.explicar_par(ia, ib, BUNDLE["tfidfs"]),
            "aviso": "Resultado orientativo: una persona debe revisar el caso."}
