"""
09 - Ensamblaje de novo: reconstruir la secuencia desde los fragmentos
========================================================================
Este modulo toma los miles de lecturas (fragmentos) y los ensambla en
UNA sola secuencia consenso. Es como armar un rompecabezas.

En secuenciacion de amplicones (como 18S rRNA), todos los reads
empiezan desde el mismo punto (el primer de PCR), asi que el ensamblaje
es directo: apilar todos los reads y votar base por base.

Algoritmo:
  1. Apilar todos los reads R1 (todos empiezan del mismo primer)
  2. En cada posicion, la base mas frecuente gana (consenso por mayoria)
  3. Hacer lo mismo con R2 (reverse complement)
  4. Buscar zona de solapamiento entre consenso R1 y consenso R2
  5. Fusionar en UNA sola secuencia final

Esto es el equivalente simplificado de lo que hacen herramientas
como PEAR + samtools consensus, pero implementado en Python.
"""

import os
import sys
import numpy as np
from collections import Counter


def reverse_complement(seq):
    """Complemento reverso de una secuencia."""
    comp = {'A': 'T', 'T': 'A', 'G': 'C', 'C': 'G'}
    return ''.join(comp.get(b, 'N') for b in reversed(seq))


def construir_consenso_amplicon(ruta_fasta, nombre=""):
    """
    Construye secuencia consenso apilando reads de amplicon.

    Como todos los reads empiezan desde el mismo primer,
    posicion 0 de cada read = posicion 0 del amplicon.
    Solo apilamos y votamos.

    Args:
        ruta_fasta: archivo FASTA con reads
        nombre: nombre para mostrar en pantalla

    Returns:
        tuple: (secuencia_consenso, coberturas_por_posicion)
    """
    if not nombre:
        nombre = os.path.basename(ruta_fasta)

    print(f"\n  Procesando: {nombre}")

    # Leer todos los reads
    secuencias = []
    with open(ruta_fasta, 'r') as f:
        seq = []
        for linea in f:
            linea = linea.rstrip()
            if linea.startswith('>'):
                if seq:
                    secuencias.append(''.join(seq))
                seq = []
            else:
                seq.append(linea)
        if seq:
            secuencias.append(''.join(seq))

    n_reads = len(secuencias)
    max_len = max(len(s) for s in secuencias)
    print(f"    {n_reads:,} reads, longitud max: {max_len} bp")

    # Apilar y contar bases en cada posicion
    conteos = np.zeros((max_len, 4), dtype=np.int32)
    base_idx = {'A': 0, 'T': 1, 'G': 2, 'C': 3}

    for seq in secuencias:
        for pos, base in enumerate(seq):
            if base in base_idx:
                conteos[pos, base_idx[base]] += 1

    # Generar consenso: en cada posicion, la base con mas votos
    idx_base = {0: 'A', 1: 'T', 2: 'G', 3: 'C'}
    consenso = []
    coberturas = []

    for pos in range(max_len):
        total = np.sum(conteos[pos])
        if total == 0:
            break  # No hay mas datos
        coberturas.append(int(total))
        consenso.append(idx_base[np.argmax(conteos[pos])])

    secuencia = ''.join(consenso)
    print(f"    Consenso: {len(secuencia)} bp")
    print(f"    Cobertura: {min(coberturas)}x - {max(coberturas)}x "
          f"(promedio {sum(coberturas)/len(coberturas):.0f}x)")

    return secuencia, coberturas


def construir_consenso_r2(secuencias_rc):
    """
    Construye consenso de R2 alineando desde la derecha.

    R2 despues de reverse-complement tiene el extremo del primer
    a la DERECHA. Alineamos desde la derecha para que las posiciones
    del primer coincidan entre todos los reads.

    Ejemplo (alineamiento derecho):
      Read corto:        ------GCTCGTAGTTGGATCTCG
      Read largo:  ATAGCGTATATTGCTCGTAGTTGGATCTCG
      El extremo derecho (primer) coincide.
    """
    print(f"\n  Procesando: R2 reverse-complement (alineado desde el final)")
    print(f"    {len(secuencias_rc):,} reads")

    max_len = max(len(s) for s in secuencias_rc)

    # Apilar alineando desde la derecha
    conteos = np.zeros((max_len, 4), dtype=np.int32)
    base_idx = {'A': 0, 'T': 1, 'G': 2, 'C': 3}

    for seq in secuencias_rc:
        offset = max_len - len(seq)  # Desplazar para alinear a la derecha
        for pos, base in enumerate(seq):
            if base in base_idx:
                conteos[offset + pos, base_idx[base]] += 1

    idx_base = {0: 'A', 1: 'T', 2: 'G', 3: 'C'}
    consenso = []
    coberturas = []

    # Recorrer desde la izquierda, pero solo tomar posiciones con cobertura suficiente
    # (al menos 5 reads para evitar artefactos del borde)
    min_cov = 5
    inicio_real = -1

    for pos in range(max_len):
        total = np.sum(conteos[pos])
        if total >= min_cov and inicio_real < 0:
            inicio_real = pos
        if inicio_real >= 0 and total >= min_cov:
            coberturas.append(int(total))
            consenso.append(idx_base[np.argmax(conteos[pos])])

    secuencia = ''.join(consenso)
    print(f"    Consenso: {len(secuencia)} bp (descartando bordes con <{min_cov}x cobertura)")
    if coberturas:
        print(f"    Cobertura: {min(coberturas)}x - {max(coberturas)}x "
              f"(promedio {sum(coberturas)/len(coberturas):.0f}x)")

    return secuencia, coberturas


def encontrar_solapamiento(seq_a, seq_b, min_overlap=15, min_identidad=90):
    """
    Busca zona de solapamiento entre el final de seq_a y el inicio de seq_b.

    Returns:
        tuple: (posicion_en_a, longitud_solapamiento, identidad) o None
    """
    mejor = None
    mejor_score = 0

    max_overlap = min(len(seq_a), len(seq_b))

    for overlap in range(min_overlap, max_overlap + 1):
        zona_a = seq_a[len(seq_a) - overlap:]
        zona_b = seq_b[:overlap]
        matches = sum(1 for a, b in zip(zona_a, zona_b) if a == b)
        identidad = matches / overlap * 100

        if identidad >= min_identidad and matches > mejor_score:
            mejor = (len(seq_a) - overlap, overlap, identidad)
            mejor_score = matches

    return mejor


def ensamblar_de_novo(ruta_r1, ruta_r2, ruta_salida):
    """
    Ensambla reads de amplicon en una secuencia consenso.

    Pasos:
      1. Consenso de R1 (forward)
      2. Consenso de R2 (reverse complement)
      3. Buscar solapamiento entre ambos consensos
      4. Fusionar en una secuencia final

    Args:
        ruta_r1: FASTA con reads forward
        ruta_r2: FASTA con reads reverse
        ruta_salida: donde guardar el consenso final
    """
    print(f"\n{'=' * 60}")
    print(f"  ENSAMBLAJE DE NOVO (sin referencia)")
    print(f"{'=' * 60}")

    # Paso 1: Consenso de R1
    print(f"\n  --- Paso 1: Consenso R1 (forward) ---")
    consenso_r1, cob_r1 = construir_consenso_amplicon(ruta_r1, "R1 forward")

    # Paso 2: Consenso de R2 (reverse complement, alineado desde el final)
    print(f"\n  --- Paso 2: Consenso R2 (reverse complement) ---")

    # Leer R2 y hacer reverse complement
    # IMPORTANTE: R2_RC se debe alinear desde el FINAL (el extremo del primer),
    # no desde el inicio (que tiene artefactos de Illumina como poly-G)
    seqs_r2_rc = []
    with open(ruta_r2, 'r') as f:
        seq = []
        for linea in f:
            linea = linea.rstrip()
            if linea.startswith('>'):
                if seq:
                    seqs_r2_rc.append(reverse_complement(''.join(seq)))
                seq = []
            else:
                seq.append(linea)
        if seq:
            seqs_r2_rc.append(reverse_complement(''.join(seq)))

    # Alinear R2_RC desde la derecha (right-align):
    # El extremo del primer (buena calidad) esta al final del R2_RC
    # Usamos construir_consenso_r2 que alinea desde la derecha
    consenso_r2, cob_r2 = construir_consenso_r2(seqs_r2_rc)

    # Paso 3: Buscar solapamiento
    print(f"\n  --- Paso 3: Buscar solapamiento R1-R2 ---")
    print(f"    R1 consenso: {len(consenso_r1)} bp")
    print(f"    R2 consenso: {len(consenso_r2)} bp")

    solapamiento = encontrar_solapamiento(consenso_r1, consenso_r2)

    if solapamiento:
        pos, largo, identidad = solapamiento
        print(f"    Solapamiento encontrado!")
        print(f"      Posicion en R1: {pos}")
        print(f"      Longitud: {largo} bp")
        print(f"      Identidad: {identidad:.1f}%")

        # Fusionar
        secuencia_final = consenso_r1[:pos] + consenso_r1[pos:] + consenso_r2[largo:]
        # Mas correcto: usar R1 hasta el solapamiento, luego R2 despues
        secuencia_final = consenso_r1 + consenso_r2[largo:]
        metodo = "merged"
    else:
        print(f"    No se encontro solapamiento (el amplicon es mas largo que R1+R2)")
        print(f"    Se generaran ambos consensos por separado")
        secuencia_final = None
        metodo = "separados"

    # Paso 4: Guardar resultado
    print(f"\n  --- Paso 4: Guardar resultado ---")

    with open(ruta_salida, 'w') as f:
        if secuencia_final:
            f.write(f">consenso_ensamblado length={len(secuencia_final)} "
                    f"method=de_novo_merged\n")
            for i in range(0, len(secuencia_final), 80):
                f.write(secuencia_final[i:i+80] + '\n')
            print(f"    Secuencia final: {len(secuencia_final)} bp (fusionada)")
        else:
            f.write(f">consenso_R1_forward length={len(consenso_r1)} "
                    f"method=de_novo reads={sum(1 for _ in open(ruta_r1) if _.startswith('>'))}\n")
            for i in range(0, len(consenso_r1), 80):
                f.write(consenso_r1[i:i+80] + '\n')
            f.write(f">consenso_R2_reverse length={len(consenso_r2)} "
                    f"method=de_novo reads={len(seqs_r2_rc)}\n")
            for i in range(0, len(consenso_r2), 80):
                f.write(consenso_r2[i:i+80] + '\n')
            print(f"    Consenso R1: {len(consenso_r1)} bp")
            print(f"    Consenso R2: {len(consenso_r2)} bp")

    # Perfil de cobertura ASCII
    print(f"\n  Perfil de cobertura R1:")
    _mostrar_perfil(cob_r1, len(consenso_r1))
    print(f"\n  Perfil de cobertura R2:")
    _mostrar_perfil(cob_r2, len(consenso_r2))

    print(f"\n  Archivo guardado: {ruta_salida}")

    return {
        "metodo": metodo,
        "consenso_r1_len": len(consenso_r1),
        "consenso_r2_len": len(consenso_r2),
        "secuencia_final_len": len(secuencia_final) if secuencia_final else None,
        "cobertura_r1_promedio": sum(cob_r1) / len(cob_r1),
        "cobertura_r2_promedio": sum(cob_r2) / len(cob_r2),
    }


def _mostrar_perfil(coberturas, longitud):
    """Muestra un perfil de cobertura en ASCII."""
    n_bins = min(60, longitud)
    bin_size = max(1, longitud // n_bins)
    max_cov = max(coberturas)

    barra = ""
    for b in range(n_bins):
        inicio = b * bin_size
        fin = min(inicio + bin_size, longitud)
        if inicio >= len(coberturas):
            barra += " "
            continue
        cov = sum(coberturas[inicio:fin]) / (fin - inicio)
        if cov == 0:
            barra += " "
        elif cov < max_cov * 0.25:
            barra += "."
        elif cov < max_cov * 0.50:
            barra += ":"
        elif cov < max_cov * 0.75:
            barra += "#"
        else:
            barra += "@"

    print(f"    0 bp |{barra}| {longitud} bp")
    print(f"          '@'=alto '#'=medio ':'=bajo '.'=muy bajo")


if __name__ == "__main__":
    _dir = os.path.dirname(os.path.abspath(__file__))

    carpeta_fasta = os.path.join(_dir, "RESULTADOS", "04_fasta_final")
    ruta_r1 = os.path.join(carpeta_fasta, "SRR13558497_1_limpio.fasta")
    ruta_r2 = os.path.join(carpeta_fasta, "SRR13558497_2_limpio.fasta")
    ruta_salida = os.path.join(_dir, "RESULTADOS", "secuencia_consenso.fasta")

    for ruta in [ruta_r1, ruta_r2]:
        if not os.path.exists(ruta):
            print(f"No encontrado: {ruta}")
            print("Ejecuta primero: python 04_pipeline.py")
            sys.exit(1)

    stats = ensamblar_de_novo(ruta_r1, ruta_r2, ruta_salida)

    print(f"\n{'=' * 60}")
    print(f"  QUE SIGNIFICA ESTO?")
    print(f"  {'-' * 50}")
    print(f"  Tomamos miles de fragmentos (reads) y los apilamos.")
    print(f"  En cada posicion, la base mas comun gana.")
    print(f"  R1 cubre {stats['consenso_r1_len']} bp del inicio del gen.")
    print(f"  R2 cubre {stats['consenso_r2_len']} bp del final del gen.")
    if stats['secuencia_final_len']:
        print(f"  Fusionados: {stats['secuencia_final_len']} bp totales.")
    else:
        print(f"  No se solapan (el gen es mas largo que los reads).")
        print(f"  Se guardaron ambos consensos por separado.")
    print(f"{'=' * 60}")
    print(f"\n  Archivo: {ruta_salida}")
    print(f"  Compatible con MEGA, BLAST, GenBank, etc.")
