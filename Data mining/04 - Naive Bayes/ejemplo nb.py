# =============================================================================
# FAMILIA NAIVE BAYES 
# =============================================================================
#
# ÍNDICE:
#   1. GaussianNB       → Variables continuas (distribución normal)
#   2. MultinomialNB    → Conteos / frecuencias (texto, n-gramas)
#   3. BernoulliNB      → Variables binarias (presencia / ausencia)
#   4. CategoricalNB    → Variables categóricas nominales (label-encoded)
#   5. MixedNB          → Dataset con variables de diferente tipo (mixto)
#
# 
#   ┌─────────────────────────────┬────────────────────┐
#   │ Tipo de feature             │ Algoritmo          │
#   ├─────────────────────────────┼────────────────────┤
#   │ Continua (float)            │ GaussianNB         │
#   │ Conteo entero (0,1,2,...)   │ MultinomialNB      │
#   │ Binaria (0/1, True/False)   │ BernoulliNB        │
#   │ Categórica (label-encoded)  │ CategoricalNB      │
#   │ Mezcla de tipos             │ MixedNB (manual)   │
#   └─────────────────────────────┴────────────────────┘
#
# =============================================================================

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

# ─────────────────────────────────────────────────────────────────────────────
# SECCIÓN 1 — GaussianNB
# Cuándo usarlo: features continuas que siguen una distribución normal
# Ejemplos reales: temperatura, peso, salario, edad, coordenadas GPS
# Cómo funciona: modela P(xᵢ | y) como una gaussiana N(μ, σ²)
# ─────────────────────────────────────────────────────────────────────────────

print("=" * 60)
print("  SECCIÓN 1 — GaussianNB (variables continuas)")
print("=" * 60)

from sklearn.naive_bayes import GaussianNB
from sklearn.datasets import load_iris

# Dataset Iris: 4 features continuas, 3 clases (setosa, versicolor, virginica)
iris = load_iris()
X_iris, y_iris = iris.data, iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X_iris, y_iris, test_size=0.3, random_state=42
)

gnb = GaussianNB()
gnb.fit(X_train, y_train)
y_pred_gnb = gnb.predict_proba(X_test)

print("\nDataset: Iris (4 features continuas → longitud/ancho sépalos y pétalos)")
print(f"Clases: {iris.target_names.tolist()}\n")
print(classification_report(y_test, y_pred_gnb, target_names=iris.target_names))

# ¿Qué aprendió el modelo? Media y varianza por clase y feature
print("Medias aprendidas por clase (θ_μ):")
df_means = pd.DataFrame(
    gnb.theta_,
    columns=iris.feature_names,
    index=[f"Clase {c}" for c in iris.feature_names]
)
print(df_means.round(2))


# ─────────────────────────────────────────────────────────────────────────────
# SECCIÓN 2 — MultinomialNB
# Cuándo usarlo: features que representan CONTEOS o FRECUENCIAS enteras (≥ 0)
# Ejemplos reales: bag-of-words, TF, n-gramas, número de veces que aparece X
# Cómo funciona: modela P(xᵢ | y) como una distribución multinomial
# ⚠ IMPORTANTE: no admite valores negativos ni floats arbitrarios
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("  SECCIÓN 2 — MultinomialNB (conteos / frecuencias)")
print("=" * 60)

from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import CountVectorizer

corpus = [
    # SPAM (label 0)
    "oferta exclusiva gana dinero ahora",
    "comprar barato oferta limitada",
    "dinero fácil gana ya",
    "oferta especial comprar hoy barato",
    # NO SPAM (label 1)
    "hola cómo estás quedamos mañana",
    "nos vemos el viernes a las ocho",
    "recuerda traer el libro de clase",
    "buenas tardes quedamos para estudiar",
]
y_corpus = [0, 0, 0, 0, 1, 1, 1, 1]

# CountVectorizer convierte texto en matriz de conteos de palabras
vectorizer = CountVectorizer()
X_counts = vectorizer.fit_transform(corpus)

mnb = MultinomialNB(alpha=1.0)   # alpha = suavizado de Laplace
mnb.fit(X_counts, y_corpus)

# Predecir mensajes nuevos
nuevos = ["oferta barato dinero fácil", "quedamos mañana para estudiar"]
X_nuevos = vectorizer.transform(nuevos)   # ⚠ transform, NUNCA fit_transform
preds = mnb.predict(X_nuevos)
probas = mnb.predict_proba(X_nuevos)

print("\nDataset: Clasificación SPAM vs NO SPAM (conteo de palabras)")
print(f"Vocabulario aprendido ({len(vectorizer.vocabulary_)} palabras):", list(vectorizer.vocabulary_.keys()))

print("\nPredicciones sobre mensajes nuevos:")
for msg, pred, prob in zip(nuevos, preds, probas):
    etiqueta = "SPAM" if pred == 0 else "NO SPAM"
    print(f"  '{msg}' → {etiqueta}  (P(spam)={prob[0]:.2f}, P(no spam)={prob[1]:.2f})")

# Palabras más reveladoras por clase
log_probs = mnb.feature_log_prob_   # shape: (n_clases, n_features)
vocab = vectorizer.get_feature_names_out()
print("\nTop 3 palabras más reveladoras de SPAM:")
top_spam = np.argsort(log_probs[0])[-3:][::-1]
print("  ", [vocab[i] for i in top_spam])
print("Top 3 palabras más reveladoras de NO SPAM:")
top_nospam = np.argsort(log_probs[1])[-3:][::-1]
print("  ", [vocab[i] for i in top_nospam])


# ─────────────────────────────────────────────────────────────────────────────
# SECCIÓN 3 — BernoulliNB
# Cuándo usarlo: features BINARIAS (0/1), presencia o ausencia de algo
# Ejemplos reales: aparece/no aparece una palabra, síntoma sí/no, flag on/off
# Cómo funciona: modela P(xᵢ=1|y) y P(xᵢ=0|y) como Bernoulli
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("  SECCIÓN 3 — BernoulliNB (variables binarias 0/1)")
print("=" * 60)

from sklearn.naive_bayes import BernoulliNB

# Dataset binario: síntomas médicos (0=ausente, 1=presente)
# Predecir diagnóstico: 0=sano, 1=enfermo
sintomas = pd.DataFrame({
    "fiebre":     [1, 1, 0, 0, 1, 0, 1, 0],
    "tos":        [1, 0, 1, 0, 1, 1, 0, 0],
    "fatiga":     [1, 1, 0, 0, 1, 0, 0, 1],
    "dolor_garg": [0, 1, 1, 0, 1, 1, 0, 0],
})
diagnostico = [1, 1, 0, 0, 1, 1, 0, 0]   # 1=enfermo, 0=sano

X_sint = sintomas.values
y_sint = np.array(diagnostico)

bnb = BernoulliNB(alpha=1.0)
bnb.fit(X_sint, y_sint)

# Predecir un paciente nuevo
paciente_nuevo = np.array([[1, 1, 0, 1]])   # fiebre+tos+dolor garganta, sin fatiga
pred_paciente = bnb.predict(paciente_nuevo)
prob_paciente = bnb.predict_proba(paciente_nuevo)

print("\nDataset: Diagnóstico médico por síntomas binarios")
print(f"Features: {sintomas.columns.tolist()}")
print(f"\nPaciente nuevo: {dict(zip(sintomas.columns, paciente_nuevo[0]))}")
estado = "ENFERMO" if pred_paciente[0] == 1 else "SANO"
print(f"Diagnóstico predicho: {estado}")
print(f"P(sano)={prob_paciente[0][0]:.2f}, P(enfermo)={prob_paciente[0][1]:.2f}")

# Probabilidades aprendidas por el modelo P(feature=1 | clase)
print("\nProbabilidad de que el síntoma esté PRESENTE dado el diagnóstico:")
df_probs = pd.DataFrame(
    np.exp(bnb.feature_log_prob_),
    columns=sintomas.columns,
    index=["P(·|sano)", "P(·|enfermo)"]
)
print(df_probs.round(2))


# ─────────────────────────────────────────────────────────────────────────────
# SECCIÓN 4 — CategoricalNB
# Cuándo usarlo: features categóricas NOMINALES codificadas con OrdinalEncoder
# Ejemplos reales: color, país, marca, nivel de estudios, tipo de contrato
# Cómo funciona: modela P(xᵢ=c|y) como distribución categórica
# ⚠ Requiere OrdinalEncoder (enteros ≥ 0), NO One-Hot Encoding
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("  SECCIÓN 4 — CategoricalNB (variables categóricas)")
print("=" * 60)

from sklearn.naive_bayes import CategoricalNB
from sklearn.preprocessing import OrdinalEncoder

datos_cat = pd.DataFrame({
    "clima":     ["soleado", "nublado", "lluvioso", "soleado", "lluvioso", "nublado", "soleado", "lluvioso"],
    "viento":    ["fuerte", "débil", "débil", "débil", "fuerte", "fuerte", "débil", "débil"],
    "humedad":   ["alta", "normal", "alta", "normal", "alta", "normal", "normal", "alta"],
    "jugar":     ["no", "sí", "no", "sí", "no", "sí", "sí", "no"],
})

X_cat = datos_cat[["clima", "viento", "humedad"]]
y_cat = datos_cat["jugar"]

# OrdinalEncoder: convierte categorías a enteros (0, 1, 2, ...)
enc = OrdinalEncoder()
X_cat_enc = enc.fit_transform(X_cat)

cat_nb = CategoricalNB(alpha=1.0)
cat_nb.fit(X_cat_enc, y_cat)

y_pred_cat = cat_nb.predict(X_cat_enc)

print("\nDataset: ¿Jugar al tenis? (variables categóricas nominales)")
print(f"Features: {X_cat.columns.tolist()}")
print("\nCategorías aprendidas por el OrdinalEncoder:")
for feat, cats in zip(X_cat.columns, enc.categories_):
    print(f"  {feat}: {cats.tolist()}")

print("\nPredicciones vs. etiquetas reales:")
df_res = X_cat.copy()
df_res["real"] = y_cat.values
df_res["predicho"] = y_pred_cat
print(df_res.to_string(index=False))

# Predecir un día nuevo
dia_nuevo_df = pd.DataFrame([{"clima": "soleado", "viento": "débil", "humedad": "normal"}])
dia_nuevo_enc = enc.transform(dia_nuevo_df)
pred_dia = cat_nb.predict(dia_nuevo_enc)
print(f"\nDía nuevo (soleado, viento débil, humedad normal) → ¿Jugar? {pred_dia[0].upper()}")


# ─────────────────────────────────────────────────────────────────────────────
# SECCIÓN 5 — MixedNB (Algoritmo Mixto)
# Cuándo usarlo: dataset con features de DIFERENTES tipos simultáneamente
# Estrategia: calcular log-verosimilitudes por separado con el NB adecuado
#             para cada grupo de variables y sumarlas (independencia NB)
#
# Base matemática:
#   log P(y|X) ∝ log P(y)
#                + Σ log P(xᵢ|y)  [Gaussian, para continuas]
#                + Σ log P(xᵢ|y)  [Bernoulli, para binarias]
#
# Esta suma es válida porque NB asume independencia entre features
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("  SECCIÓN 5 — MixedNB (algoritmo mixto)")
print("=" * 60)

from sklearn.naive_bayes import GaussianNB, BernoulliNB
from sklearn.preprocessing import LabelEncoder

# Dataset con tipos mixtos: predecir si un cliente comprará (1) o no (0)
clientes = pd.DataFrame({
    # Continuas → GaussianNB
    "edad":         [25, 45, 35, 52, 23, 41, 60, 29, 38, 55],
    "ingresos_k":   [20, 80, 45, 90, 18, 60, 75, 30, 50, 85],
    # Binarias → BernoulliNB
    "tiene_tarjeta":[0,  1,  1,  1,  0,  1,  1,  0,  1,  1 ],
    "es_premium":   [0,  1,  0,  1,  0,  0,  1,  0,  1,  1 ],
    # Target
    "compra":       [0,  1,  0,  1,  0,  1,  1,  0,  1,  1 ],
})

X_cont  = clientes[["edad", "ingresos_k"]].values      # → GaussianNB
X_bin   = clientes[["tiene_tarjeta", "es_premium"]].values  # → BernoulliNB
y_mix   = clientes["compra"].values

# ── Entrenamiento de cada sub-modelo ──────────────────────────────────────────
gnb_mix = GaussianNB()
bnb_mix = BernoulliNB(alpha=1.0)

gnb_mix.fit(X_cont, y_mix)
bnb_mix.fit(X_bin,  y_mix)

# ── Predicción combinando log-verosimilitudes ─────────────────────────────────
# predict_joint_log_proba devuelve log P(y, X) por clase → shape (n, n_clases)
log_joint_gauss    = gnb_mix.predict_joint_log_proba(X_cont)   # log P(y) + log P(cont|y)
log_likelihood_bin = bnb_mix.predict_log_proba(X_bin)          # log P(bin|y)  (ya incluye prior)
log_prior          = np.log(gnb_mix.class_prior_)              # log P(y) — lo sumamos sólo una vez

# Combinación: restamos el prior duplicado del segundo modelo
log_combined = log_joint_gauss + log_likelihood_bin - log_prior

# La clase con mayor log-probabilidad combinada es la predicción
y_pred_mix = np.argmax(log_combined, axis=1)

print("\nDataset: Predicción de compra de cliente")
print("  Features continuas  → GaussianNB  : edad, ingresos_k")
print("  Features binarias   → BernoulliNB : tiene_tarjeta, es_premium")
print()

df_mix = clientes[["edad", "ingresos_k", "tiene_tarjeta", "es_premium", "compra"]].copy()
df_mix["predicho"] = y_pred_mix
df_mix["correcto"] = (df_mix["compra"] == df_mix["predicho"]).map({True: "✓", False: "✗"})
print(df_mix.to_string(index=False))

acc = (y_mix == y_pred_mix).mean()
print(f"\nAccuracy MixedNB: {acc:.0%}")

print("\n── Comparación: si usáramos sólo GaussianNB para todo ──")
gnb_solo = GaussianNB()
gnb_solo.fit(np.hstack([X_cont, X_bin]), y_mix)
y_pred_solo = gnb_solo.predict(np.hstack([X_cont, X_bin]))
acc_solo = (y_mix == y_pred_solo).mean()
print(f"Accuracy GaussianNB puro (fuerza gaussiana en binarias): {acc_solo:.0%}")

print("\n── Conclusión ──────────────────────────────────────────")
print("  Cada familia NB modela la distribución real de sus features.")
print("  Usar la distribución incorrecta degrada el modelo.")
print("  MixedNB respeta la naturaleza de cada variable.")


# ─────────────────────────────────────────────────────────────────────────────
# RESUMEN COMPARATIVO
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("  RESUMEN: ¿Qué NB usar según el tipo de variable?")
print("=" * 60)
print("""
  ┌──────────────────┬─────────────────────────────────────────────┐
  │ Algoritmo        │ Tipo de feature ideal                       │
  ├──────────────────┼─────────────────────────────────────────────┤
  │ GaussianNB       │ Continua (float), distribución ≈ normal     │
  │ MultinomialNB    │ Conteos enteros ≥ 0 (frecuencias, TF)       │
  │ BernoulliNB      │ Binaria (0/1), presencia / ausencia         │
  │ CategoricalNB    │ Categórica nominal (OrdinalEncoded)         │
  │ MixedNB          │ Mezcla: combinar los anteriores por grupo   │
  └──────────────────┴─────────────────────────────────────────────┘

  Hiperparámetro común → alpha (suavizado de Laplace):
    alpha=0 : sin suavizado (peligroso si hay categorías no vistas)
    alpha=1 : suavizado estándar (recomendado)
    alpha>1 : suavizado agresivo, más sesgo pero menos varianza
""")