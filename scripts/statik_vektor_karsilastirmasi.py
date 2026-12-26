"""Deney 7e: Birimin boyutu, dil modeli olmadan ne kadar okunabilir? (GPU gerekmez)

Aynı birimler, aynı doğrusal sınıflandırıcı; özellik olarak karakter n-gramları ve sabit kelime vektörleri.
  unit   : birim-dışarıda-bırak (34 birim, 9 sınıf; ana deneydeki test)
  family : aile-dışarıda-bırak (m, km, cm... birlikte çıkar; Deney 7A ile aynı 49 birim, 30 aile, 7 sınıf)
Vektörler repoda yok. gensim-data'dan indirin (toplam ~2,1 GB):
  https://github.com/piskvorky/gensim-data/releases  →  glove-wiki-gigaword-300.gz, word2vec-google-news-300.gz
Kullanım: python scripts/statik_vektor_karsilastirmasi.py GLOVE.gz WORD2VEC.gz
"""
import csv, gzip, io, json, os, sys
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import RidgeClassifierCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
UNIT = {"length": "m km cm mm", "time": "s ms min h", "mass": "kg g mg lb", "force": "N kN dyn", "energy": "J kJ eV cal",
        "power": "W kW MW hp", "pressure": "Pa kPa bar atm", "frequency": "Hz kHz MHz GHz", "voltage": "V kV mV"}
FAM = {
    "length":   [["m", "km", "cm", "mm", "nm"], ["ft"], ["inch"], ["yd"], ["mile"]],
    "time":     [["s", "ms", "ns"], ["min"], ["h"], ["day"], ["year"]],
    "mass":     [["g", "kg", "mg"], ["lb"], ["oz"], ["ton"]],
    "force":    [["N", "kN"], ["dyn"], ["lbf"], ["kgf"]],
    "energy":   [["J", "kJ", "MJ"], ["eV", "keV", "MeV"], ["cal", "kcal"], ["erg"], ["BTU"]],
    "power":    [["W", "kW", "MW"], ["hp"]],
    "pressure": [["Pa", "kPa", "MPa"], ["bar", "mbar"], ["atm"], ["psi"], ["Torr"]],
}
FU = [(u, c, f"{c}:{fam[0]}") for c, fams in FAM.items() for fam in fams for u in fam]
N={"m":"meter","km":"kilometer","cm":"centimeter","mm":"millimeter","s":"second","ms":"millisecond","min":"minute","h":"hour","kg":"kilogram","g":"gram","mg":"milligram","lb":"pound","N":"newton","kN":"kilonewton","dyn":"dyne","J":"joule","kJ":"kilojoule","eV":"electronvolt","cal":"calorie","W":"watt","kW":"kilowatt","MW":"megawatt","hp":"horsepower","Pa":"pascal","kPa":"kilopascal","bar":"bar","atm":"atmosphere","Hz":"hertz","kHz":"kilohertz","MHz":"megahertz","GHz":"gigahertz","V":"volt","kV":"kilovolt","mV":"millivolt"}
N.update({'nm': 'nanometer', 'ft': 'foot', 'inch': 'inch', 'yd': 'yard', 'mile': 'mile', 'ns': 'nanosecond', 'day': 'day', 'year': 'year', 'oz': 'ounce', 'ton': 'ton', 'lbf': 'pound-force', 'kgf': 'kilogram-force', 'MJ': 'megajoule', 'keV': 'kiloelectronvolt', 'MeV': 'megaelectronvolt', 'kcal': 'kilocalorie', 'erg': 'erg', 'BTU': 'BTU', 'MPa': 'megapascal', 'mbar': 'millibar', 'psi': 'psi', 'Torr': 'torr'})

WANT = set(N) | {u.lower() for u in N} | {f(v) for v in N.values() for f in (str, lambda v: v + "s", str.capitalize)}

def read(path, binary):          # yalnızca gereken sözcükleri tutar
    out = {}; f = io.BufferedReader(gzip.open(path, "rb"), 1 << 22); n, d = map(int, f.readline().split())
    for _ in range(n):
        if binary:
            w = bytearray()
            while (c := f.read(1)) != b" ":
                if c != b"\n": w += c
            v = f.read(4 * d); w = w.decode("utf8", "ignore")
            if w in WANT: out[w] = np.frombuffer(v, np.float32)
        else:
            w, _, r = f.readline().partition(b" "); w = w.decode("utf8", "ignore")
            if w in WANT: out[w] = np.array(r.split(), np.float32)
    return out
def look(V, ws): return next((V[w] for w in ws if w in V), np.zeros(300, np.float32))
def grams(ws): return CountVectorizer(analyzer="char_wb", ngram_range=(1, 3), lowercase=False).fit_transform(ws).toarray().astype(float)
def names(u): return [N[u], N[u] + "s", N[u].capitalize()]

glove, w2v = read(sys.argv[1], False), read(sys.argv[2], True)
SPLITS = {"unit": [(u, c, u) for c, us in UNIT.items() for u in us.split()], "family": FU}
S7 = json.load(open(f"{ROOT}/results/deney7/deney7_summary.json", encoding="utf-8"))
rng = np.random.default_rng(0); out = {}
for split, items in SPLITS.items():
    U, y, g = (np.array([t[j] for t in items]) for j in range(3)); G = list(dict.fromkeys(g))
    B = rng.integers(0, len(G), (10000, len(G)))
    F = {"char n-grams, symbol": grams(list(U)), "char n-grams, name": grams([N[u] for u in U]),
         "GloVe, symbol": np.stack([look(glove, [u.lower()]) for u in U]), "GloVe, name": np.stack([look(glove, names(u)) for u in U]),
         "word2vec, symbol": np.stack([look(w2v, [u]) for u in U]), "word2vec, name": np.stack([look(w2v, names(u)) for u in U])}
    print(f"--- {split}: {len(U)} birim, {len(G)} grup"); out[split] = {}
    for k, X in F.items():
        best = None
        for scaled in (True, False):         # taban çizgisi lehine: iki ön işlemden iyisi alınır
            a = []
            for h in G:
                te = g == h; c = RidgeClassifierCV(alphas=np.logspace(-3, 4, 15), class_weight="balanced")
                c = make_pipeline(StandardScaler(), c) if scaled else c
                a.append((c.fit(X[~te], y[~te]).predict(X[te]) == y[te]).mean())
            a = np.array(a); best = a if best is None or a.mean() > best.mean() else best
        r = dict(acc=best.mean(), lo=np.percentile(best[B].mean(1), 2.5), hi=np.percentile(best[B].mean(1), 97.5))
        if split == "family":                # model, aynı ailelerde, önceden sabit 10. katman; eşli bootstrap
            for m in ("Qwen3-1.7B", "SmolLM2-1.7B-Instruct"):
                bu = S7[m]["A_family_out"]["10"]["by_unit"]; d = np.array([np.mean([bu[u] for u in U[g == h]]) for h in G]) - best
                r[m + " (layer 10) minus this"] = dict(diff=d.mean(), lo=np.percentile(d[B].mean(1), 2.5), hi=np.percentile(d[B].mean(1), 97.5))
        out[split][k] = r; print(f"{k:22s}", {a: ({x: round(float(z), 2) for x, z in b.items()} if isinstance(b, dict) else round(float(b), 2)) for a, b in r.items()})
json.dump(out, open(f"{ROOT}/results/deney7/static_baselines.json", "w"), indent=1, default=float)
