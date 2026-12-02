"""Características de un par de códigos C++. Lo usan model/train.py y app.py."""
import hashlib
import re
import zlib

import numpy as np
import tree_sitter_cpp
from rapidfuzz.distance import Jaro, JaroWinkler, Levenshtein
from tree_sitter import Language, Parser

MAX_TOK = 1500
AST_MAX_NODES = 4000

KW = dict(
    CONTROL={"if", "else", "for", "while", "do", "switch", "case", "default", "try", "catch",
             "return", "break", "continue", "throw", "goto"},
    TYPE={"int", "long", "double", "float", "bool", "char", "short", "void", "unsigned",
          "signed", "auto", "string", "size_t", "wchar_t"},
    MODIFIER={"public", "private", "protected", "static", "const", "constexpr", "virtual",
              "inline", "extern", "mutable", "volatile", "friend", "explicit", "register"},
    OTHERKW={"new", "delete", "class", "struct", "union", "namespace", "using", "template",
             "typename", "this", "nullptr", "NULL", "true", "false", "enum", "operator",
             "sizeof", "typedef"})

TOKEN_RE = re.compile(r"""
    (?P<STRING>"(?:\\.|[^"\\])*")|(?P<CHAR>'(?:\\.|[^'\\])*')|(?P<NUMBER>\b\d[\w.]*\b)|
    (?P<WORD>[A-Za-z_$][\w$]*)|
    (?P<COMPARE>==|!=|<=|>=)|
    (?P<ASSIGN>(?:<<|>>|[+\-*/%&|^])?=)|
    (?P<LOGIC>&&|\|\||!)|
    (?P<PUNCT>::|->|[;,.\[\]])|
    (?P<ARITH>\+\+|--|<<|>>|[+\-*/%&|^~?:])|
    (?P<COMPARE1><|>)|
    (?P<PAREN>[()])|(?P<BRACE>[{}])
""", re.X)

SYM = {"CONTROL": "C", "TYPE": "T", "MODIFIER": "M", "OTHERKW": "K", "IDENT": "I", "NUMBER": "N",
       "STRING": "S", "CHAR": "H", "ARITH": "A", "ASSIGN": "E", "COMPARE": "P", "LOGIC": "L",
       "PAREN": "(", "BRACE": "{", "PUNCT": ";"}

COMMENT_RE = re.compile(r"""("(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')|//[^\n]*|/\*.*?\*/""", re.S)
PREPROC_RE = re.compile(r"^[ \t]*#[^\n]*", re.M)


INCLUDE_RE = re.compile(r'#[ \t]*include[ \t]*(?:<[^<>\n]*>|"[^"\n]*")')
# Para código de UNA línea: no se sabe dónde acaba un comentario // o una directiva,
# así que se quita solo la marca y nunca el resto del programa.
COMMENT_UNA_LINEA_RE = re.compile(r"""("(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')|//|/\*.*?\*/""", re.S)
DIRECTIVA_RE = re.compile(r"#[ \t]*(?:define|undef|ifdef|ifndef|if|elif|else|endif|pragma)\b")


def normalize(code):
    code = str(code).replace("\r\n", "\n").replace("\r", "\n")
    una_linea = "\n" not in code.strip()
    comentarios = COMMENT_UNA_LINEA_RE if una_linea else COMMENT_RE
    code = comentarios.sub(lambda m: m.group(1) or "\n" * m.group(0).count("\n") or " ", code)
    code = INCLUDE_RE.sub(" ", code)          # quita solo el #include, no lo que sigue
    if una_linea:
        return DIRECTIVA_RE.sub(" ", code)
    return PREPROC_RE.sub("", code)


def tokenize(code):
    """Devuelve (secuencia de tokens abstractos, esqueleto de control)."""
    toks, skel = [], []
    for m in TOKEN_RE.finditer(normalize(code)):
        k, v = m.lastgroup, m.group()
        if k == "COMPARE1":
            k = "COMPARE"
        elif k == "WORD":
            k = next((cat for cat in ("CONTROL", "TYPE", "MODIFIER", "OTHERKW") if v in KW[cat]), "IDENT")
        toks.append(SYM[k])
        if k == "CONTROL":
            skel.append(v[0])
        elif k == "BRACE":
            skel.append(v)
        if len(toks) >= MAX_TOK:
            break
    return "".join(toks), "".join(skel)


def code_key(code):
    return hashlib.md5(re.sub(r"\s+", "", normalize(code)).encode()).hexdigest()


# ---------- AST ----------
CPP = Language(tree_sitter_cpp.language())
CONTROL_NODES = {"if_statement", "for_statement", "for_range_loop", "while_statement",
                 "do_statement", "switch_statement", "try_statement"}
TS_SKIP = {"translation_unit", "comment"}
AST_LEAF = {"identifier", "field_identifier", "number_literal", "string_literal", "char_literal",
            "primitive_type", "type_identifier", "namespace_identifier", "string_content",
            "escape_sequence"}


def _preorden(node):
    stack = [node]
    while stack:
        n = stack.pop()
        if n.is_named:
            yield n
        stack.extend(reversed(n.children))


def _forma(node, depth=2):
    hijos = [c for c in node.children if c.is_named and c.type not in AST_LEAF and c.type not in TS_SKIP]
    if depth == 0 or not hijos:
        return node.type
    return node.type + "(" + ",".join(_forma(c, depth - 1) for c in hijos) + ")"


def ast_info(code):
    src = normalize(code).encode("utf-8", errors="replace")
    tree = Parser(CPP).parse(src)     # un parser por llamada: seguro con peticiones simultáneas
    seq, subs = [], []
    for node in _preorden(tree.root_node):
        if node.type in TS_SKIP:
            continue
        seq.append(node.type)
        if node.type in CONTROL_NODES:
            subs.append((_forma(node), node.start_point[0] + 1))
        if len(seq) >= AST_MAX_NODES:
            break
    if not seq:
        return None
    s = [t for t in seq if t not in AST_LEAF]
    return {"seq": seq, "subs": subs,
            "ng3": ["|".join(s[i:i + 3]) for i in range(len(s) - 2)],
            "ng4": ["|".join(s[i:i + 4]) for i in range(len(s) - 3)]}


# ---------- Características ----------
def _ngrams(s, n):
    return {s[i:i + n] for i in range(max(len(s) - n + 1, 1))}


def _jaccard_dice(a, b, n=3):
    A, B = _ngrams(a, n), _ngrams(b, n)
    inter, union = len(A & B), len(A | B)
    return (inter / union if union else 1.0,
            2 * inter / (len(A) + len(B)) if (A or B) else 1.0)


def _winnow(s, k=5, w=4):
    hs = [zlib.crc32(s[i:i + k].encode()) for i in range(max(len(s) - k + 1, 1))]
    if len(hs) <= w:
        return set(hs)
    return {min(hs[i:i + w]) for i in range(len(hs) - w + 1)}


LEX_FEATS = ["jaccard", "dice", "jaccard5", "lev_dist", "lev_ratio", "jaro", "jaro_winkler",
             "winnow_jaccard", "winnow_contain", "len_min", "len_max", "len_ratio",
             "skel_jaccard", "skel_lev_ratio"]
AST_DOCS = {"ast_subtree_tfidf": "subs", "ast_ngram3_tfidf": "ng3", "ast_ngram4_tfidf": "ng4"}
AST_FEATS = ["ast_ok", "ast_lev_ratio"] + list(AST_DOCS)
FEATS = LEX_FEATS + AST_FEATS


def lex_features(code_a, code_b):
    ta, sa = tokenize(code_a)
    tb, sb = tokenize(code_b)
    jac, dice = _jaccard_dice(ta, tb, 3)
    jac5, _ = _jaccard_dice(ta, tb, 5)
    wa, wb = _winnow(ta), _winnow(tb)
    w_inter = len(wa & wb)
    sjac, _ = _jaccard_dice(sa, sb, 3)
    la, lb = len(ta), len(tb)
    return [jac, dice, jac5,
            Levenshtein.distance(ta, tb),
            Levenshtein.normalized_similarity(ta, tb),
            Jaro.similarity(ta, tb),
            JaroWinkler.similarity(ta, tb),
            w_inter / len(wa | wb) if (wa or wb) else 1.0,
            w_inter / min(len(wa), len(wb)) if (wa and wb) else 0.0,
            min(la, lb), max(la, lb), min(la, lb) / max(la, lb) if max(la, lb) else 1.0,
            sjac,
            Levenshtein.normalized_similarity(sa, sb) if (sa or sb) else 1.0]


def ast_seq_features(ia, ib):
    if ia is None or ib is None:
        return [0.0] + [-1.0] * (len(AST_FEATS) - 1)
    return [1.0, Levenshtein.normalized_similarity(ia["seq"], ib["seq"])] + [np.nan] * len(AST_DOCS)


def identidad(doc):
    """Sustituye al lambda del TfidfVectorizer (el lambda no se puede guardar con joblib)."""
    return doc


def doc_de(info, campo):
    return [s for s, _ in info["subs"]] if campo == "subs" else info[campo]


def vector_par(code_a, code_b, tfidfs):
    """Lo que usa la API: dos códigos -> (matriz 1 x n_características, ast_a, ast_b)."""
    ia, ib = ast_info(code_a), ast_info(code_b)
    x = np.array(lex_features(code_a, code_b) + ast_seq_features(ia, ib), dtype=float)
    if ia is not None and ib is not None:
        for feat, (vec, campo) in tfidfs.items():
            M = vec.transform([doc_de(ia, campo), doc_de(ib, campo)])
            x[FEATS.index(feat)] = float(M[0].multiply(M[1]).sum())
    return x.reshape(1, -1), ia, ib


# ---------- Evidencia para el docente ----------
def explicar_par(ia, ib, tfidfs, top=5, minimo=0.6):
    """Subárboles de control más parecidos, con su línea. A igual similitud, primero los más raros."""
    if ia is None or ib is None:
        return []
    vec, _ = tfidfs["ast_subtree_tfidf"]
    idf = dict(zip(vec.get_feature_names_out(), vec.idf_))
    raro = float(max(idf.values(), default=1.0))
    cand = []
    for i, (sa, _) in enumerate(ia["subs"][:200]):
        for j, (sb, _) in enumerate(ib["subs"][:200]):
            sim = Levenshtein.normalized_similarity(sa, sb)
            if sim >= minimo:
                cand.append((sim, float(idf.get(sa, raro)), i, j))
    usados_a, usados_b, out = set(), set(), []
    for sim, _, i, j in sorted(cand, reverse=True):
        if i in usados_a or j in usados_b:
            continue
        usados_a.add(i)
        usados_b.add(j)
        out.append({"estructura": ia["subs"][i][0].split("(")[0], "similitud": round(sim, 3),
                    "linea_a": ia["subs"][i][1], "linea_b": ib["subs"][j][1]})
        if len(out) == top:
            break
    return out
