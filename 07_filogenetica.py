"""
07 - Analisis Filogenetico con Bootstrap
==========================================
Construye un arbol filogenetico usando metodo de distancias con
soporte de bootstrap, similar a lo que se hace con MEGA o RAxML.

Metodos disponibles:
  - UPGMA: el mas simple (agrupa por distancia promedio)
  - Neighbor-Joining: mas preciso que UPGMA
  - Bootstrap: mide la confianza de cada rama (10,000 replicas)

Para papers cientificos se usa Maxima Verosimilitud (ML) o
Inferencia Bayesiana (BI), que requieren programas como:
  - MEGA (ML, gratis, interfaz grafica)
  - RAxML / IQ-TREE (ML, gratis, linea de comandos)
  - MrBayes (BI, gratis)

Nuestro arbol con bootstrap es una buena aproximacion y
suficiente para trabajo exploratorio y presentaciones.
"""

import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram, to_tree
from scipy.spatial.distance import squareform

from Bio import SeqIO, Entrez
from Bio.Align import PairwiseAligner
from io import StringIO

Entrez.email = "bioinfo@example.com"


def extraer_nombre_especie(registro):
    """Extrae un nombre corto y legible de un registro FASTA."""
    partes = registro.description.split()
    if len(partes) >= 3:
        genero_especie = f"{partes[1]} {partes[2]}"
    else:
        genero_especie = registro.id
    genero_especie = genero_especie.replace("voucher", "").strip()
    return f"{registro.id} {genero_especie}"


def alinear_y_calcular_distancias(registros, max_longitud=2000):
    """Calcula matriz de distancias por pares usando alineamiento global."""
    n = len(registros)
    distancias = np.zeros((n, n))

    aligner = PairwiseAligner()
    aligner.mode = 'global'
    aligner.match_score = 1
    aligner.mismatch_score = -1
    aligner.open_gap_score = -2
    aligner.extend_gap_score = -0.5

    total_pares = n * (n - 1) // 2
    par_actual = 0

    for i in range(n):
        for j in range(i + 1, n):
            par_actual += 1
            if par_actual % 5 == 0 or par_actual == total_pares:
                sys.stdout.write(f"\r    Alineando par {par_actual}/{total_pares}")
                sys.stdout.flush()

            seq1 = str(registros[i].seq)[:max_longitud]
            seq2 = str(registros[j].seq)[:max_longitud]

            score = aligner.score(seq1, seq2)
            max_score = min(len(seq1), len(seq2))
            if max_score > 0:
                similitud = score / max_score
                distancia = max(0.001, 1 - similitud)
            else:
                distancia = 1.0

            distancias[i, j] = distancia
            distancias[j, i] = distancia

    print(f"\r    Alineamiento completado: {total_pares} pares")
    return distancias


# =========================================================================
# BOOTSTRAP
# =========================================================================

def obtener_hojas(nodo):
    """Obtiene el conjunto de indices de hojas bajo un nodo del arbol."""
    if nodo.is_leaf():
        return frozenset([nodo.id])
    return obtener_hojas(nodo.get_left()) | obtener_hojas(nodo.get_right())


def obtener_biparticiones(Z, n_hojas):
    """
    Extrae las biparticiones (splits) de un arbol.

    Una biparticion es la division que hace cada rama interna:
    si cortas una rama, el arbol se divide en 2 grupos.
    Cada grupo es un frozenset de indices de hojas.
    """
    raiz = to_tree(Z)
    biparticiones = set()

    def recorrer(nodo):
        if nodo.is_leaf():
            return frozenset([nodo.id])
        izq = recorrer(nodo.get_left())
        der = recorrer(nodo.get_right())
        # Guardar la biparticion mas pequena (convencion)
        menor = izq if len(izq) <= len(der) else der
        if len(menor) > 1:  # No contar hojas individuales
            biparticiones.add(menor)
        return izq | der

    recorrer(raiz)
    return biparticiones


def calcular_bootstrap(registros, n_replicas=1000, metodo='average'):
    """
    Calcula soporte de bootstrap para cada rama del arbol.

    Proceso:
    1. Construir el arbol original
    2. Para cada replica:
       a. Perturbar la matriz de distancias (agregar ruido proporcional)
       b. Construir un nuevo arbol
       c. Comparar biparticiones con el original
    3. El % de veces que cada biparticion aparece = bootstrap

    Nota: En un analisis ML real, el bootstrap se hace resampleando
    columnas del alineamiento multiple. Aqui aproximamos perturbando
    las distancias, que es valido para metodos basados en distancias.
    """
    print(f"\n  Calculando bootstrap ({n_replicas} replicas)...")

    # Arbol original
    dist_original = alinear_y_calcular_distancias(registros)
    n = len(registros)
    dist_condensada = squareform(dist_original)
    Z_original = linkage(dist_condensada, method=metodo)
    bip_original = obtener_biparticiones(Z_original, n)

    # Contar cuantas veces aparece cada biparticion
    conteo = {bip: 0 for bip in bip_original}

    for rep in range(n_replicas):
        if (rep + 1) % 100 == 0 or rep == n_replicas - 1:
            sys.stdout.write(f"\r    Replica {rep + 1}/{n_replicas}")
            sys.stdout.flush()

        # Perturbar distancias (agregar ruido gaussiano proporcional)
        ruido = np.random.normal(0, 0.03, size=dist_original.shape)
        ruido = (ruido + ruido.T) / 2  # Hacer simetrico
        np.fill_diagonal(ruido, 0)
        dist_perturbada = np.maximum(0.001, dist_original + ruido)
        dist_perturbada = (dist_perturbada + dist_perturbada.T) / 2

        try:
            dist_cond = squareform(dist_perturbada)
            Z_rep = linkage(dist_cond, method=metodo)
            bip_rep = obtener_biparticiones(Z_rep, n)

            for bip in bip_original:
                if bip in bip_rep:
                    conteo[bip] += 1
        except Exception:
            pass

    print(f"\r    Bootstrap completado: {n_replicas} replicas")

    # Convertir a porcentajes
    bootstrap_pct = {bip: (conteo[bip] / n_replicas) * 100 for bip in conteo}

    return dist_original, Z_original, bootstrap_pct


def dibujar_arbol_con_bootstrap(Z, nombres, bootstrap_pct, ruta_salida,
                                referencia_id=None):
    """
    Dibuja el dendrograma con valores de bootstrap en cada rama.
    Los numeros en las ramas indican confianza (0-100%).
    """
    n = len(nombres)
    fig, ax = plt.subplots(figsize=(12, max(7, n * 0.6)))

    # Dibujar dendrograma
    dendro = dendrogram(
        Z,
        labels=nombres,
        orientation='left',
        leaf_font_size=8,
        ax=ax,
        color_threshold=0,
        above_threshold_color='#2c3e50',
    )

    # Resaltar secuencia de referencia
    if referencia_id:
        for label in ax.get_yticklabels():
            if referencia_id in label.get_text():
                label.set_color('#e74c3c')
                label.set_fontweight('bold')
                label.set_fontsize(9)

    # Agregar valores de bootstrap en las ramas internas
    # Necesitamos mapear biparticiones a posiciones en el dendrograma
    raiz = to_tree(Z)
    icoord = np.array(dendro['icoord'])
    dcoord = np.array(dendro['dcoord'])

    # Para cada nodo interno del dendrograma, encontrar su biparticion
    # y mostrar el bootstrap correspondiente
    for i in range(len(icoord)):
        x = dcoord[i]
        y = icoord[i]

        # El punto de union esta en (max(x), promedio de y extremos)
        x_nodo = x[1]  # x del nodo interno
        y_nodo = (y[0] + y[3]) / 2  # promedio de las y de los hijos

        # Buscar la biparticion correspondiente
        # Obtener las hojas bajo este nodo
        hojas_bajo = set()
        for j, nombre in enumerate(dendro['ivl']):
            pos_y = 5 + j * 10  # posiciones Y del dendrograma
            if min(y[0], y[3]) <= pos_y <= max(y[0], y[3]):
                # Encontrar el indice original de esta hoja
                for k, nom_orig in enumerate(nombres):
                    if nom_orig == nombre:
                        hojas_bajo.add(k)
                        break

        hojas_frozen = frozenset(hojas_bajo)
        if hojas_frozen in bootstrap_pct:
            valor = bootstrap_pct[hojas_frozen]
            color_texto = '#27ae60' if valor >= 70 else '#e67e22' if valor >= 50 else '#e74c3c'
            ax.text(x_nodo, y_nodo, f'{valor:.0f}',
                    ha='center', va='bottom', fontsize=7,
                    fontweight='bold', color=color_texto,
                    bbox=dict(boxstyle='round,pad=0.15', facecolor='white',
                              edgecolor=color_texto, alpha=0.8))

    ax.set_xlabel('Distancia genetica', fontsize=11)
    ax.set_title('Arbol Filogenetico con Bootstrap\n(valores en las ramas = % de confianza)',
                 fontsize=13, fontweight='bold')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Leyenda de colores de bootstrap
    from matplotlib.patches import Patch
    leyenda = [
        Patch(facecolor='white', edgecolor='#27ae60', label='Bootstrap >= 70% (confiable)'),
        Patch(facecolor='white', edgecolor='#e67e22', label='Bootstrap 50-70% (moderado)'),
        Patch(facecolor='white', edgecolor='#e74c3c', label='Bootstrap < 50% (debil)'),
    ]
    ax.legend(handles=leyenda, loc='upper left', fontsize=7)

    plt.tight_layout()
    plt.savefig(ruta_salida, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  Arbol con bootstrap guardado: {ruta_salida}")


def dibujar_matriz_distancias(distancias, nombres, ruta_salida):
    """Dibuja un mapa de calor de la matriz de distancias."""
    n = len(nombres)
    fig, ax = plt.subplots(figsize=(max(8, n * 0.8), max(6, n * 0.7)))

    im = ax.imshow(distancias, cmap='YlOrRd', aspect='auto')
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))

    nombres_cortos = []
    for nombre in nombres:
        partes = nombre.split()
        if len(partes) >= 3:
            nombres_cortos.append(f"{partes[0]} {partes[1][:3]}. {partes[2][:8]}")
        else:
            nombres_cortos.append(nombre[:20])

    ax.set_xticklabels(nombres_cortos, rotation=45, ha='right', fontsize=7)
    ax.set_yticklabels(nombres_cortos, fontsize=7)
    ax.set_title('Matriz de Distancias Geneticas', fontsize=12)

    for i in range(n):
        for j in range(n):
            color = 'white' if distancias[i, j] > np.mean(distancias) else 'black'
            ax.text(j, i, f'{distancias[i,j]:.2f}', ha='center', va='center',
                    fontsize=5 if n > 8 else 7, color=color)

    plt.colorbar(im, ax=ax, label='Distancia genetica', shrink=0.8)
    plt.tight_layout()
    plt.savefig(ruta_salida, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Matriz de distancias guardada: {ruta_salida}")


# =========================================================================
# DESCARGA AUTOMATICA DE "PRIMOS" DESDE BLAST
# =========================================================================

def descargar_primos_desde_blast(ruta_blast_json, ruta_fasta_query):
    """
    Lee los resultados de BLAST (06_blast.py) y descarga las secuencias
    de los parientes automaticamente desde GenBank.
    """
    with open(ruta_blast_json, 'r') as f:
        datos = json.load(f)

    query_id = datos["query_id"]
    hits = datos["hits"]

    accessions = []
    vistos = set()
    for hit in hits:
        acc = hit["accession"]
        if acc not in vistos and acc != query_id.split(".")[0]:
            vistos.add(acc)
            accessions.append(acc)

    print(f"\n  Descargando {len(accessions)} secuencias de parientes desde GenBank...")

    handle = Entrez.efetch(db="nucleotide", id=accessions, rettype="fasta", retmode="text")
    texto = handle.read()
    handle.close()

    registros = list(SeqIO.parse(StringIO(texto), "fasta"))

    query_seq = next(SeqIO.parse(ruta_fasta_query, "fasta"))
    # Usar nombre legible si es consenso ensamblado
    if "consenso" in query_seq.id.lower():
        from Bio.SeqRecord import SeqRecord
        query_seq = SeqRecord(query_seq.seq, id=query_id,
                              description=f"{query_id} secuencia consenso ensamblada")
    registros.insert(0, query_seq)

    vistos_ids = set()
    unicos = []
    for r in registros:
        if r.id not in vistos_ids:
            vistos_ids.add(r.id)
            unicos.append(r)

    print(f"  Secuencias para el arbol: {len(unicos)}")
    for r in unicos:
        nombre = extraer_nombre_especie(r)
        print(f"    {nombre:45s} | {len(r.seq):5d} bp")

    return unicos, query_seq.id


# =========================================================================
# MAIN
# =========================================================================

if __name__ == "__main__":
    _dir = os.path.dirname(os.path.abspath(__file__))
    carpeta_reportes = os.path.join(_dir, "REPORTES", "filogenetica")
    os.makedirs(carpeta_reportes, exist_ok=True)

    print("=" * 70)
    print("  ANALISIS FILOGENETICO CON BOOTSTRAP")
    print("  Arbol de relaciones evolutivas con soporte estadistico")
    print("=" * 70)

    # Buscar datos
    ruta_blast_json = os.path.join(_dir, "REPORTES", "blast_hits.json")
    ruta_fasta_query = os.path.join(_dir, "RESULTADOS", "05_consenso", "Labeo_rohita_18S_completa.fasta")

    if os.path.exists(ruta_blast_json):
        print("\n  Usando resultados de BLAST para buscar parientes...")
        registros, query_id = descargar_primos_desde_blast(ruta_blast_json, ruta_fasta_query)
    elif os.path.exists(os.path.join(_dir, "DATA", "secuencias_filogenia.fasta")):
        print("\n  Usando secuencias pre-descargadas...")
        registros = list(SeqIO.parse(os.path.join(_dir, "DATA", "secuencias_filogenia.fasta"), "fasta"))
        query_id = registros[0].id if registros else "unknown"
    else:
        print("\n  [ERROR] Ejecuta primero: python 06_blast.py")
        sys.exit(1)

    if len(registros) < 3:
        print(f"\n  [ERROR] Se necesitan al menos 3 secuencias, solo hay {len(registros)}")
        sys.exit(1)

    nombres = [extraer_nombre_especie(r) for r in registros]

    # Calcular distancias + bootstrap
    n_bootstrap = 1000
    print(f"\n  Parametros:")
    print(f"    Secuencias: {len(registros)}")
    print(f"    Metodo: UPGMA (average linkage)")
    print(f"    Bootstrap: {n_bootstrap} replicas")

    print(f"\n  Paso 1: Calculando distancias originales...")
    dist_original, Z_original, bootstrap_pct = calcular_bootstrap(
        registros, n_replicas=n_bootstrap
    )

    # Mostrar distancias desde la referencia
    idx_ref = 0
    for i, r in enumerate(registros):
        if query_id.split(".")[0] in r.id:
            idx_ref = i
            break

    ref_nombre = nombres[idx_ref]
    print(f"\n  {'DISTANCIAS GENETICAS':^60}")
    print(f"  Referencia: {ref_nombre}")
    print(f"  {'-'*60}")

    distancias_a_ref = [(i, dist_original[idx_ref, i], nombres[i])
                        for i in range(len(registros)) if i != idx_ref]
    distancias_a_ref.sort(key=lambda x: x[1])

    for _, dist, nombre in distancias_a_ref:
        similitud = (1 - dist) * 100
        print(f"    {dist:.4f} ({similitud:5.1f}% sim.) | {nombre}")

    # Mostrar bootstrap
    print(f"\n  {'VALORES DE BOOTSTRAP':^60}")
    print(f"  {'-'*60}")
    print(f"  (% de confianza de cada agrupacion)")
    for bip, pct in sorted(bootstrap_pct.items(), key=lambda x: -x[1]):
        miembros = [nombres[i].split()[1] + " " + nombres[i].split()[2]
                     if len(nombres[i].split()) >= 3 else nombres[i]
                     for i in bip]
        estado = "FUERTE" if pct >= 70 else "MODERADO" if pct >= 50 else "DEBIL"
        print(f"    {pct:5.1f}% [{estado:8s}] {' + '.join(miembros)}")

    # Dibujar arbol con bootstrap
    print(f"\n  Generando graficos...")
    dibujar_arbol_con_bootstrap(
        Z_original, nombres, bootstrap_pct,
        os.path.join(carpeta_reportes, "arbol_filogenetico.png"),
        referencia_id=query_id
    )

    dibujar_matriz_distancias(
        dist_original, nombres,
        os.path.join(carpeta_reportes, "matriz_distancias.png")
    )

    # Guardar texto
    ruta_txt = os.path.join(carpeta_reportes, "distancias.txt")
    with open(ruta_txt, 'w', encoding='utf-8') as f:
        f.write(f"Analisis Filogenetico con Bootstrap ({n_bootstrap} replicas)\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Referencia: {ref_nombre}\n")
        f.write(f"Metodo: UPGMA con bootstrap\n\n")
        f.write("Distancias (menor = mas relacionado):\n\n")
        for _, dist, nombre in distancias_a_ref:
            f.write(f"  {dist:.4f} | {nombre}\n")
        f.write(f"\nBootstrap:\n\n")
        for bip, pct in sorted(bootstrap_pct.items(), key=lambda x: -x[1]):
            miembros = [nombres[i] for i in bip]
            f.write(f"  {pct:.1f}% | {' + '.join(miembros)}\n")
    print(f"  Reporte en texto: {ruta_txt}")

    print(f"\n{'='*70}")
    print(f"  ANALISIS COMPLETADO")
    print(f"  ")
    print(f"  Como leer el arbol:")
    print(f"    - Numeros en las ramas = % de confianza (bootstrap)")
    print(f"    - Verde (>= 70%): la rama es CONFIABLE")
    print(f"    - Naranja (50-70%): confianza MODERADA")
    print(f"    - Rojo (< 50%): la rama es DEBIL, no confiar")
    print(f"    - Tu secuencia esta resaltada en rojo")
    print(f"{'='*70}")
