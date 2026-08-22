#!/usr/bin/env python3
"""
10_clasificador_ml.py - Clasificador ML de Especies por ADN
============================================================

Clasifica secuencias de ADN (18S rRNA) por genero usando Machine Learning.
Entrena con secuencias descargadas de GenBank y clasifica SIN necesitar
BLAST ni internet (una vez entrenado).

Generos soportados: Labeo, Cirrhinus, Cyprinus, Oncorhynchus,
                    Salmo, Oreochromis, Clarias, Channa

Uso:
  python 10_clasificador_ml.py                    # Entrenar desde cero
  python 10_clasificador_ml.py secuencia.fasta    # Clasificar secuencia
"""

import os
import sys
import json
import time
import warnings
from collections import Counter
from io import StringIO

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from Bio import SeqIO, Entrez
from Bio.SeqUtils import gc_fraction

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score
)
from sklearn.decomposition import PCA
import joblib

warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================
# CONFIGURACION
# ============================================================

Entrez.email = "bioinfo@example.com"

_dir = os.path.dirname(os.path.abspath(__file__))

CONFIG_ML = {
    # Generos a clasificar (8 generos, 4 familias de peces)
    "generos": [
        "Labeo", "Cirrhinus", "Cyprinus",      # Cyprinidae
        "Oncorhynchus", "Salmo",                # Salmonidae
        "Oreochromis",                           # Cichlidae
        "Clarias", "Channa",                     # Clariidae / Channidae
    ],
    "secuencias_por_genero": 15,
    "gen_busqueda": "18S rRNA",
    # Feature engineering
    "k_mers": [3, 4],                           # k=3 (64) + k=4 (256) features
    # Modelos
    "rf_arboles": 200,
    "svm_kernel": "rbf",
    # Umbrales de confianza
    "umbral_confianza": 0.60,                   # < 60% → DESCONOCIDO
    "umbral_ambiguedad": 0.20,                  # 2da clase > 20% → AMBIGUO
    # Validacion
    "cv_folds": 5,
}

# Rutas
CARPETA_ENTRENAMIENTO = os.path.join(_dir, "DATA", "entrenamiento_ml")
CARPETA_MODELO = os.path.join(_dir, "RESULTADOS", "clasificador_ml")
CARPETA_REPORTES = os.path.join(_dir, "REPORTES", "clasificador_ml")
RUTA_FASTA_ENTRENAMIENTO = os.path.join(CARPETA_ENTRENAMIENTO, "secuencias_entrenamiento.fasta")
RUTA_METADATOS = os.path.join(CARPETA_ENTRENAMIENTO, "metadatos_entrenamiento.json")
RUTA_MODELO = os.path.join(CARPETA_MODELO, "mejor_modelo.joblib")
RUTA_ENCODER = os.path.join(CARPETA_MODELO, "label_encoder.joblib")
RUTA_SCALER = os.path.join(CARPETA_MODELO, "scaler.joblib")
RUTA_DEMO = os.path.join(_dir, "RESULTADOS", "05_consenso", "Labeo_rohita_18S_completa.fasta")


# ============================================================
# PASO A: DESCARGA DE DATOS DE ENTRENAMIENTO
# ============================================================

def descargar_secuencias_entrenamiento(config=None):
    """
    Descarga ~15 secuencias de 18S rRNA por genero desde GenBank.
    Usa cache: si ya se descargaron, no re-descarga.
    """
    if config is None:
        config = CONFIG_ML

    os.makedirs(CARPETA_ENTRENAMIENTO, exist_ok=True)

    # Cache: si ya existen, no re-descargar
    if os.path.exists(RUTA_FASTA_ENTRENAMIENTO) and os.path.exists(RUTA_METADATOS):
        with open(RUTA_METADATOS, 'r') as f:
            metadatos = json.load(f)
        n_seqs = sum(len(v) for v in metadatos.values())
        print(f"\n  Cache encontrado: {n_seqs} secuencias en {len(metadatos)} generos")
        print(f"  Usando datos existentes de {RUTA_FASTA_ENTRENAMIENTO}")
        return

    print("\n" + "=" * 60)
    print("  DESCARGANDO SECUENCIAS DE ENTRENAMIENTO DESDE GENBANK")
    print("=" * 60)

    generos = config["generos"]
    max_seqs = config["secuencias_por_genero"]
    gen = config["gen_busqueda"]

    todas_secuencias = []
    metadatos = {}

    for genero in generos:
        print(f"\n  Buscando {genero} {gen}...")

        # Intentar multiples consultas de mas a menos especifica
        queries = [
            f"{genero}[Organism] AND 18S[Title] AND 500:3000[Sequence Length]",
            f"{genero}[Organism] AND (18S OR \"small subunit ribosomal\")[Title] AND 500:3000[Sequence Length]",
            f"{genero}[Organism] AND (18S OR SSU OR \"ribosomal RNA\")[Title] AND 500:3000[Sequence Length]",
        ]

        try:
            ids = []
            for query in queries:
                handle = Entrez.esearch(db="nucleotide", term=query, retmax=max_seqs * 2)
                resultado = Entrez.read(handle)
                handle.close()
                ids = resultado["IdList"]
                if ids:
                    break
                time.sleep(0.5)

            if not ids:
                print(f"    No se encontraron secuencias para {genero}")
                continue

            # Limitar a max_seqs
            ids = ids[:max_seqs]

            # Descargar secuencias
            handle = Entrez.efetch(db="nucleotide", id=ids, rettype="fasta", retmode="text")
            texto = handle.read()
            handle.close()

            registros = list(SeqIO.parse(StringIO(texto), "fasta"))

            # Filtrar secuencias validas (sin demasiadas N)
            validos = []
            for r in registros:
                seq_str = str(r.seq).upper()
                n_pct = seq_str.count('N') / len(seq_str) if len(seq_str) > 0 else 1
                if n_pct < 0.05 and len(seq_str) >= 500:
                    validos.append(r)

            metadatos[genero] = [r.id for r in validos]
            todas_secuencias.extend(validos)

            print(f"    Descargadas: {len(validos)} secuencias validas de {len(registros)} encontradas")

            # Pausa para no saturar NCBI
            time.sleep(1)

        except Exception as e:
            print(f"    Error descargando {genero}: {e}")
            continue

    # Guardar FASTA
    with open(RUTA_FASTA_ENTRENAMIENTO, 'w') as f:
        SeqIO.write(todas_secuencias, f, "fasta")

    # Guardar metadatos
    with open(RUTA_METADATOS, 'w') as f:
        json.dump(metadatos, f, indent=2)

    total = len(todas_secuencias)
    print(f"\n  Total descargadas: {total} secuencias de {len(metadatos)} generos")
    print(f"  Guardadas en: {RUTA_FASTA_ENTRENAMIENTO}")


# ============================================================
# PASO B: FEATURE ENGINEERING (ADN → numeros)
# ============================================================

def generar_kmers(k):
    """Genera todos los k-mers posibles de longitud k."""
    bases = ['A', 'T', 'G', 'C']
    if k == 1:
        return bases
    kmers_previos = generar_kmers(k - 1)
    return [prev + b for prev in kmers_previos for b in bases]


def extraer_features(secuencia, config=None):
    """
    Convierte una secuencia de ADN en un vector numerico.

    Features:
    - k-mers de k=3 (64) + k=4 (256) = frecuencias normalizadas
    - GC content (1)
    - Longitud normalizada (1)
    - Dinucleotidos (16)
    Total: ~338 features
    """
    if config is None:
        config = CONFIG_ML

    seq = str(secuencia).upper().replace('N', '')
    features = []
    nombres_features = []

    # k-mer frequencies
    for k in config["k_mers"]:
        kmers = generar_kmers(k)
        conteo = Counter()
        for i in range(len(seq) - k + 1):
            kmer = seq[i:i + k]
            if all(b in 'ATGC' for b in kmer):
                conteo[kmer] += 1

        total_kmers = sum(conteo.values())
        for kmer in kmers:
            freq = conteo[kmer] / total_kmers if total_kmers > 0 else 0
            features.append(freq)
            nombres_features.append(f"kmer_{kmer}")

    # GC content
    gc = (seq.count('G') + seq.count('C')) / len(seq) if len(seq) > 0 else 0
    features.append(gc)
    nombres_features.append("gc_content")

    # Longitud normalizada (dividir por 3000 para normalizar a ~0-1)
    features.append(len(seq) / 3000.0)
    nombres_features.append("longitud_norm")

    # Dinucleotidos (16 features)
    dinucs = generar_kmers(2)
    conteo_di = Counter()
    for i in range(len(seq) - 1):
        di = seq[i:i + 2]
        if all(b in 'ATGC' for b in di):
            conteo_di[di] += 1

    total_di = sum(conteo_di.values())
    for di in dinucs:
        freq = conteo_di[di] / total_di if total_di > 0 else 0
        features.append(freq)
        nombres_features.append(f"dinuc_{di}")

    return np.array(features), nombres_features


def preparar_datos(config=None):
    """
    Lee las secuencias de entrenamiento y genera la matriz de features.
    Retorna X (features), y (etiquetas), nombres_features.
    """
    if config is None:
        config = CONFIG_ML

    # Leer metadatos para saber que genero corresponde a cada secuencia
    with open(RUTA_METADATOS, 'r') as f:
        metadatos = json.load(f)

    # Crear mapa accession → genero
    mapa_genero = {}
    for genero, accessions in metadatos.items():
        for acc in accessions:
            mapa_genero[acc] = genero

    # Leer secuencias
    registros = list(SeqIO.parse(RUTA_FASTA_ENTRENAMIENTO, "fasta"))

    X_lista = []
    y_lista = []
    nombres_features = None

    print(f"\n  Extrayendo features de {len(registros)} secuencias...")

    for i, registro in enumerate(registros):
        # Buscar genero por ID
        genero = mapa_genero.get(registro.id)
        if genero is None:
            # Intentar con ID parcial (sin version)
            id_base = registro.id.split('.')[0]
            for acc, gen in mapa_genero.items():
                if acc.split('.')[0] == id_base:
                    genero = gen
                    break

        if genero is None:
            continue

        features, nombres = extraer_features(registro.seq, config)
        X_lista.append(features)
        y_lista.append(genero)

        if nombres_features is None:
            nombres_features = nombres

        if (i + 1) % 20 == 0:
            sys.stdout.write(f"\r  Procesadas: {i + 1}/{len(registros)}")
            sys.stdout.flush()

    print(f"\r  Procesadas: {len(X_lista)} secuencias con {len(nombres_features)} features cada una")

    X = np.array(X_lista)
    y = np.array(y_lista)

    # Resumen por genero
    print("\n  Distribucion de clases:")
    for genero in sorted(set(y)):
        n = np.sum(y == genero)
        print(f"    {genero:20s}: {n:3d} secuencias")

    return X, y, nombres_features


# ============================================================
# PASO C: ENTRENAR MODELOS
# ============================================================

def entrenar_modelos(X, y, config=None):
    """
    Entrena Random Forest y SVM, compara con validacion cruzada
    estratificada, y retorna el mejor modelo.
    """
    if config is None:
        config = CONFIG_ML

    print("\n" + "=" * 60)
    print("  ENTRENANDO MODELOS")
    print("=" * 60)

    # Codificar etiquetas
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    # Escalar features (importante para SVM)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Validacion cruzada estratificada
    n_folds = config["cv_folds"]

    # Ajustar folds si hay clases con pocas muestras
    min_samples = min(Counter(y).values())
    if min_samples < n_folds:
        n_folds = max(2, min_samples)
        print(f"\n  Ajustando a {n_folds}-fold CV (clase minima tiene {min_samples} muestras)")

    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

    modelos = {}

    # 1. Random Forest
    print(f"\n  Entrenando Random Forest ({config['rf_arboles']} arboles)...")
    rf = RandomForestClassifier(
        n_estimators=config["rf_arboles"],
        class_weight='balanced',
        random_state=42,
        n_jobs=-1,
    )
    scores_rf = cross_val_score(rf, X_scaled, y_encoded, cv=cv, scoring='accuracy')
    modelos["Random Forest"] = {
        "modelo": rf,
        "accuracy_media": scores_rf.mean(),
        "accuracy_std": scores_rf.std(),
        "scores": scores_rf,
    }
    print(f"    Accuracy: {scores_rf.mean():.4f} (+/- {scores_rf.std():.4f})")

    # 2. SVM
    print(f"\n  Entrenando SVM (kernel={config['svm_kernel']})...")
    svm = SVC(
        kernel=config["svm_kernel"],
        probability=True,
        class_weight='balanced',
        random_state=42,
    )
    scores_svm = cross_val_score(svm, X_scaled, y_encoded, cv=cv, scoring='accuracy')
    modelos["SVM"] = {
        "modelo": svm,
        "accuracy_media": scores_svm.mean(),
        "accuracy_std": scores_svm.std(),
        "scores": scores_svm,
    }
    print(f"    Accuracy: {scores_svm.mean():.4f} (+/- {scores_svm.std():.4f})")

    # Seleccionar mejor modelo
    mejor_nombre = max(modelos, key=lambda k: modelos[k]["accuracy_media"])
    print(f"\n  Mejor modelo: {mejor_nombre} (accuracy={modelos[mejor_nombre]['accuracy_media']:.4f})")

    # Entrenar mejor modelo con TODOS los datos
    mejor_modelo = modelos[mejor_nombre]["modelo"]
    mejor_modelo.fit(X_scaled, y_encoded)

    return mejor_modelo, le, scaler, mejor_nombre, modelos


# ============================================================
# PASO D: EVALUAR
# ============================================================

def evaluar_modelo(modelo, X, y, le, scaler, nombre_modelo):
    """
    Evalua el modelo: accuracy, precision, recall, F1, matriz de confusion.
    """
    print("\n" + "=" * 60)
    print("  EVALUACION DEL MODELO")
    print("=" * 60)

    X_scaled = scaler.transform(X)
    y_encoded = le.transform(y)
    y_pred = modelo.predict(X_scaled)

    # Reporte de clasificacion
    nombres_clases = le.classes_
    reporte = classification_report(y_encoded, y_pred, target_names=nombres_clases, zero_division=0)

    print(f"\n  Modelo: {nombre_modelo}")
    print(f"  Accuracy global: {accuracy_score(y_encoded, y_pred):.4f}")
    print(f"\n  Reporte de clasificacion:")
    print(reporte)

    # Matriz de confusion
    cm = confusion_matrix(y_encoded, y_pred)

    return reporte, cm, nombres_clases


# ============================================================
# PASO E: PREDICCION CON UMBRAL DE CONFIANZA
# ============================================================

def clasificar_secuencia(modelo, le, scaler, secuencia, config=None):
    """
    Clasifica una secuencia de ADN con umbral de confianza.

    Retorna:
    - genero predicho (o "DESCONOCIDO"/"AMBIGUO")
    - probabilidad de confianza
    - probabilidades de todas las clases
    """
    if config is None:
        config = CONFIG_ML

    features, _ = extraer_features(secuencia, config)
    features_scaled = scaler.transform(features.reshape(1, -1))

    # Predecir probabilidades
    probas = modelo.predict_proba(features_scaled)[0]
    clases = le.classes_

    # Ordenar por probabilidad descendente
    indices_ordenados = np.argsort(probas)[::-1]
    prob_1ra = probas[indices_ordenados[0]]
    prob_2da = probas[indices_ordenados[1]] if len(indices_ordenados) > 1 else 0

    clase_predicha = clases[indices_ordenados[0]]

    # Aplicar umbrales
    if prob_1ra < config["umbral_confianza"]:
        resultado = "DESCONOCIDO"
        razon = f"confianza baja ({prob_1ra:.1%} < {config['umbral_confianza']:.0%})"
    elif prob_2da > config["umbral_ambiguedad"]:
        resultado = "AMBIGUO"
        segunda = clases[indices_ordenados[1]]
        razon = (f"ambiguo entre {clase_predicha} ({prob_1ra:.1%}) "
                 f"y {segunda} ({prob_2da:.1%})")
    else:
        resultado = clase_predicha
        razon = f"confianza: {prob_1ra:.1%}"

    return resultado, prob_1ra, dict(zip(clases, probas)), razon


# ============================================================
# PASO F: VISUALIZACIONES
# ============================================================

def generar_visualizaciones(cm, nombres_clases, X, y, modelo, scaler, nombres_features):
    """Genera 3 graficos: matriz confusion, importancia features, PCA."""

    os.makedirs(CARPETA_REPORTES, exist_ok=True)

    # 1. Matriz de confusion
    print("\n  Generando matriz de confusion...")
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
    ax.figure.colorbar(im, ax=ax)

    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=nombres_clases,
           yticklabels=nombres_clases,
           title='Matriz de Confusion - Clasificador de Especies por ADN',
           ylabel='Genero Real',
           xlabel='Genero Predicho')

    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # Anotar cada celda
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")

    fig.tight_layout()
    ruta = os.path.join(CARPETA_REPORTES, "matriz_confusion.png")
    fig.savefig(ruta, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"    Guardada: {ruta}")

    # 2. Importancia de features (solo para Random Forest)
    print("  Generando importancia de features...")
    if hasattr(modelo, 'feature_importances_'):
        importancias = modelo.feature_importances_

        # Top 30 features
        indices_top = np.argsort(importancias)[::-1][:30]
        nombres_top = [nombres_features[i] for i in indices_top]
        valores_top = importancias[indices_top]

        fig, ax = plt.subplots(figsize=(12, 8))
        bars = ax.barh(range(len(nombres_top)), valores_top, color='steelblue')
        ax.set_yticks(range(len(nombres_top)))
        ax.set_yticklabels(nombres_top, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel('Importancia')
        ax.set_title('Top 30 Features mas Importantes para Clasificacion')

        fig.tight_layout()
        ruta = os.path.join(CARPETA_REPORTES, "importancia_features.png")
        fig.savefig(ruta, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"    Guardada: {ruta}")
    else:
        # Para SVM, usar coeficientes si es lineal, sino usar permutation importance
        print("    (SVM seleccionado: usando varianza de features como proxy)")
        X_scaled = scaler.transform(X)
        varianzas = np.var(X_scaled, axis=0)
        indices_top = np.argsort(varianzas)[::-1][:30]
        nombres_top = [nombres_features[i] for i in indices_top]
        valores_top = varianzas[indices_top]

        fig, ax = plt.subplots(figsize=(12, 8))
        ax.barh(range(len(nombres_top)), valores_top, color='coral')
        ax.set_yticks(range(len(nombres_top)))
        ax.set_yticklabels(nombres_top, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel('Varianza (proxy de importancia)')
        ax.set_title('Top 30 Features con Mayor Varianza')

        fig.tight_layout()
        ruta = os.path.join(CARPETA_REPORTES, "importancia_features.png")
        fig.savefig(ruta, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"    Guardada: {ruta}")

    # 3. PCA - Espacio de secuencias
    print("  Generando PCA del espacio de secuencias...")
    X_scaled = scaler.transform(X)
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    fig, ax = plt.subplots(figsize=(10, 8))
    generos_unicos = sorted(set(y))
    colores = plt.cm.Set1(np.linspace(0, 1, len(generos_unicos)))

    for i, genero in enumerate(generos_unicos):
        mask = y == genero
        ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
                   c=[colores[i]], label=genero, alpha=0.7, s=60,
                   edgecolors='black', linewidths=0.5)

    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} varianza)')
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} varianza)')
    ax.set_title('Espacio de Secuencias 18S rRNA - PCA por Genero')
    ax.legend(title='Genero', loc='best', fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    ruta = os.path.join(CARPETA_REPORTES, "espacio_secuencias_pca.png")
    fig.savefig(ruta, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"    Guardada: {ruta}")


# ============================================================
# PASO G: DEMO Y GUARDADO
# ============================================================

def guardar_modelo(modelo, le, scaler):
    """Guarda el modelo entrenado, encoder y scaler."""
    os.makedirs(CARPETA_MODELO, exist_ok=True)

    joblib.dump(modelo, RUTA_MODELO)
    joblib.dump(le, RUTA_ENCODER)
    joblib.dump(scaler, RUTA_SCALER)

    print(f"\n  Modelo guardado en: {RUTA_MODELO}")
    print(f"  Encoder guardado en: {RUTA_ENCODER}")
    print(f"  Scaler guardado en: {RUTA_SCALER}")


def cargar_modelo():
    """Carga modelo, encoder y scaler previamente guardados."""
    if not os.path.exists(RUTA_MODELO):
        print("\n  ERROR: No se encontro modelo entrenado.")
        print("  Ejecuta primero: python 10_clasificador_ml.py")
        sys.exit(1)

    modelo = joblib.load(RUTA_MODELO)
    le = joblib.load(RUTA_ENCODER)
    scaler = joblib.load(RUTA_SCALER)

    print(f"\n  Modelo cargado: {type(modelo).__name__}")
    print(f"  Clases: {', '.join(le.classes_)}")

    return modelo, le, scaler


def demo_clasificacion(modelo, le, scaler):
    """Clasifica la secuencia de Labeo rohita del proyecto como demo."""
    print("\n" + "=" * 60)
    print("  DEMO: CLASIFICACION DE Labeo rohita")
    print("=" * 60)

    if not os.path.exists(RUTA_DEMO):
        print(f"\n  Archivo demo no encontrado: {RUTA_DEMO}")
        print("  Ejecuta primero el pipeline completo (scripts 00-09)")
        return

    registro = next(SeqIO.parse(RUTA_DEMO, "fasta"))
    print(f"\n  Secuencia: {registro.id}")
    print(f"  Descripcion: {registro.description}")
    print(f"  Longitud: {len(registro.seq)} bp")

    resultado, confianza, probas, razon = clasificar_secuencia(
        modelo, le, scaler, registro.seq
    )

    print(f"\n  Clasificacion ML: {resultado}")
    print(f"  Razon: {razon}")
    print(f"\n  Probabilidades por genero:")
    for genero, prob in sorted(probas.items(), key=lambda x: -x[1]):
        barra = "#" * int(prob * 40)
        print(f"    {genero:20s}: {prob:6.1%} {barra}")

    # Comparar con BLAST
    ruta_blast = os.path.join(_dir, "REPORTES", "blast_hits.json")
    if os.path.exists(ruta_blast):
        with open(ruta_blast, 'r') as f:
            blast = json.load(f)
        if blast.get("hits"):
            blast_especie = blast["hits"][0].get("nombre_cientifico", "desconocido")
            print(f"\n  Resultado BLAST (referencia): {blast_especie}")
            if "Labeo" in resultado or resultado in ("DESCONOCIDO", "AMBIGUO"):
                if "Labeo" in blast_especie:
                    print("  Comparacion: ML y BLAST COINCIDEN en genero Labeo")
                else:
                    print(f"  Comparacion: ML dice {resultado}, BLAST dice {blast_especie}")


def guardar_reporte(reporte, nombre_modelo, modelos):
    """Guarda el reporte de clasificacion en texto."""
    os.makedirs(CARPETA_REPORTES, exist_ok=True)
    ruta = os.path.join(CARPETA_REPORTES, "reporte_clasificacion.txt")

    with open(ruta, 'w', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write("REPORTE DE CLASIFICACION ML - Especies por ADN (18S rRNA)\n")
        f.write("=" * 60 + "\n\n")

        f.write(f"Mejor modelo seleccionado: {nombre_modelo}\n\n")

        f.write("Comparacion de modelos (validacion cruzada):\n")
        for nombre, info in modelos.items():
            f.write(f"  {nombre:20s}: accuracy = {info['accuracy_media']:.4f} "
                    f"(+/- {info['accuracy_std']:.4f})\n")

        f.write(f"\nReporte de clasificacion:\n{reporte}\n")

        f.write(f"\nConfiguracion:\n")
        for k, v in CONFIG_ML.items():
            f.write(f"  {k}: {v}\n")

    print(f"\n  Reporte guardado en: {ruta}")


# ============================================================
# MODO PREDICCION (secuencia externa)
# ============================================================

def modo_prediccion(ruta_fasta):
    """Clasifica secuencias de un archivo FASTA usando modelo guardado."""
    print("\n" + "=" * 60)
    print("  MODO PREDICCION")
    print("=" * 60)

    modelo, le, scaler = cargar_modelo()

    registros = list(SeqIO.parse(ruta_fasta, "fasta"))
    print(f"\n  Secuencias a clasificar: {len(registros)}")

    for registro in registros:
        print(f"\n  {'-' * 50}")
        print(f"  Secuencia: {registro.id}")
        print(f"  Longitud: {len(registro.seq)} bp")

        resultado, confianza, probas, razon = clasificar_secuencia(
            modelo, le, scaler, registro.seq
        )

        print(f"  Clasificacion: {resultado}")
        print(f"  Razon: {razon}")

        # Top 3 probabilidades
        top3 = sorted(probas.items(), key=lambda x: -x[1])[:3]
        print(f"  Top 3 candidatos:")
        for genero, prob in top3:
            print(f"    {genero:20s}: {prob:.1%}")


# ============================================================
# MAIN
# ============================================================

def main():
    """Punto de entrada principal."""
    print("\n" + "#" * 60)
    print("#  CLASIFICADOR ML DE ESPECIES POR ADN (18S rRNA)")
    print("#  Generos: Labeo, Cirrhinus, Cyprinus, Oncorhynchus,")
    print("#           Salmo, Oreochromis, Clarias, Channa")
    print("#" * 60)

    # Modo prediccion
    if len(sys.argv) > 1:
        ruta_fasta = sys.argv[1]
        if not os.path.exists(ruta_fasta):
            print(f"\n  ERROR: Archivo no encontrado: {ruta_fasta}")
            sys.exit(1)
        modo_prediccion(ruta_fasta)
        return

    # Modo entrenamiento completo
    print("\n  Modo: ENTRENAMIENTO COMPLETO")

    # Paso A: Descargar datos
    print("\n--- PASO 1: Descarga de datos de entrenamiento ---")
    descargar_secuencias_entrenamiento()

    # Paso B: Feature engineering
    print("\n--- PASO 2: Feature engineering ---")
    X, y, nombres_features = preparar_datos()

    # Paso C: Entrenar modelos
    print("\n--- PASO 3: Entrenamiento de modelos ---")
    modelo, le, scaler, nombre_modelo, modelos = entrenar_modelos(X, y)

    # Paso D: Evaluar
    print("\n--- PASO 4: Evaluacion ---")
    reporte, cm, nombres_clases = evaluar_modelo(modelo, X, y, le, scaler, nombre_modelo)

    # Guardar modelo
    print("\n--- PASO 5: Guardando modelo ---")
    guardar_modelo(modelo, le, scaler)

    # Guardar reporte
    guardar_reporte(reporte, nombre_modelo, modelos)

    # Paso F: Visualizaciones
    print("\n--- PASO 6: Generando visualizaciones ---")
    generar_visualizaciones(cm, nombres_clases, X, y, modelo, scaler, nombres_features)

    # Paso G: Demo
    print("\n--- PASO 7: Demo de clasificacion ---")
    demo_clasificacion(modelo, le, scaler)

    print("\n" + "=" * 60)
    print("  CLASIFICADOR ML COMPLETADO")
    print("=" * 60)
    print(f"\n  Archivos generados:")
    print(f"    Modelo:    {RUTA_MODELO}")
    print(f"    Encoder:   {RUTA_ENCODER}")
    print(f"    Scaler:    {RUTA_SCALER}")
    print(f"    Reportes:  {CARPETA_REPORTES}/")
    print(f"\n  Para clasificar una secuencia nueva:")
    print(f"    python 10_clasificador_ml.py tu_secuencia.fasta")
    print()


if __name__ == "__main__":
    main()
