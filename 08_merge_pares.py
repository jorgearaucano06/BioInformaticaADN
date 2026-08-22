"""
08 - Merge de lecturas paired-end para MEGA
=============================================
Fusiona las lecturas R1 (forward) y R2 (reverse) en secuencias unicas.

Cuando secuencias con Illumina, cada fragmento de ADN se lee desde ambos
extremos (paired-end). R1 lee de izquierda a derecha, R2 de derecha a
izquierda. Donde se solapan, las fusionamos en una sola secuencia mas larga.

    R1: =========>............
    R2: ............<=========
    Merged: =====================

Algoritmo:
  1. Reverse-complement de R2 (porque se lee al reves)
  2. Buscar zona de solapamiento entre el final de R1 y el inicio de R2_rc
  3. Fusionar usando la base de mejor calidad en la zona de solapamiento
  4. Si no hay solapamiento suficiente, se incluye solo R1

El archivo de salida es FASTA estandar, compatible con MEGA, Geneious,
BioEdit, y cualquier software de analisis filogenetico.
"""

import os
import sys


def reverse_complement(seq):
    """Genera el complemento reverso de una secuencia de ADN."""
    complemento = {'A': 'T', 'T': 'A', 'G': 'C', 'C': 'G'}
    return ''.join(complemento.get(base, base) for base in reversed(seq))


def encontrar_solapamiento(r1, r2_rc, min_solapamiento=15, max_mismatch_pct=10):
    """
    Busca la zona de solapamiento entre R1 y R2 (ya reverse-complementado).

    Desliza R2_rc sobre el final de R1 buscando donde encajan.

    R1:    AATTCCGGAA--------
    R2_rc: --------GGAATTCCGG

    Args:
        r1: secuencia forward
        r2_rc: secuencia reverse (ya complemento reverso)
        min_solapamiento: minimo de bases que deben solaparse
        max_mismatch_pct: maximo porcentaje de mismatches permitidos

    Returns:
        int: posicion de solapamiento en R1, o -1 si no hay
    """
    len_r1 = len(r1)
    len_r2 = len(r2_rc)
    mejor_pos = -1
    mejor_identidad = 0

    # Probar diferentes posiciones de solapamiento
    # El solapamiento va desde min_solapamiento hasta el largo del read mas corto
    max_solape = min(len_r1, len_r2)

    for solape in range(min_solapamiento, max_solape + 1):
        # Zona de R1: las ultimas 'solape' bases
        zona_r1 = r1[len_r1 - solape:]
        # Zona de R2_rc: las primeras 'solape' bases
        zona_r2 = r2_rc[:solape]

        # Contar matches
        matches = sum(1 for a, b in zip(zona_r1, zona_r2) if a == b)
        identidad = matches / solape * 100

        if identidad >= (100 - max_mismatch_pct) and identidad > mejor_identidad:
            mejor_identidad = identidad
            mejor_pos = len_r1 - solape

    return mejor_pos, mejor_identidad


def merge_par(r1, r2_rc, pos_solapamiento):
    """
    Fusiona R1 y R2_rc en la posicion de solapamiento encontrada.

    En la zona de solapamiento, usa la base de R1 (asumimos que
    R1 tiene mejor calidad porque ya filtramos por calidad).
    """
    if pos_solapamiento < 0:
        return r1  # Sin solapamiento, devolver solo R1

    # Parte exclusiva de R1 + zona de solapamiento (de R1) + parte exclusiva de R2
    solapamiento_len = len(r1) - pos_solapamiento
    parte_r1 = r1  # R1 completo (incluye zona de solapamiento)
    parte_r2_extra = r2_rc[solapamiento_len:]  # Lo que R2 agrega despues del solapamiento

    return parte_r1 + parte_r2_extra


def leer_fasta(ruta):
    """Lee un archivo FASTA y devuelve dict {id_numerico: secuencia}."""
    secuencias = {}
    id_actual = None
    seq_actual = []

    with open(ruta, 'r') as f:
        for linea in f:
            linea = linea.rstrip()
            if linea.startswith('>'):
                if id_actual is not None:
                    secuencias[id_actual] = ''.join(seq_actual)
                # Extraer el numero del ID: >SRR13558497.123 123/1 -> "123"
                partes = linea[1:].split('.')
                if len(partes) > 1:
                    numero = partes[1].split()[0]
                else:
                    numero = linea[1:].split()[0]
                id_actual = numero
                seq_actual = []
            else:
                seq_actual.append(linea)

    if id_actual is not None:
        secuencias[id_actual] = ''.join(seq_actual)

    return secuencias


def merge_paired_end(ruta_r1, ruta_r2, ruta_salida,
                     min_solapamiento=15, max_mismatch_pct=10):
    """
    Fusiona lecturas paired-end R1 y R2 en un solo archivo FASTA.

    Args:
        ruta_r1: FASTA de lecturas forward (R1)
        ruta_r2: FASTA de lecturas reverse (R2)
        ruta_salida: archivo FASTA de salida
        min_solapamiento: minimo de bases que deben solaparse
        max_mismatch_pct: maximo % de mismatches en zona de solapamiento

    Returns:
        dict: estadisticas del merge
    """
    print(f"\n{'=' * 60}")
    print(f"  MERGE DE LECTURAS PAIRED-END")
    print(f"{'=' * 60}")
    print(f"  R1 (forward): {os.path.basename(ruta_r1)}")
    print(f"  R2 (reverse): {os.path.basename(ruta_r2)}")
    print(f"  Min solapamiento: {min_solapamiento} bp")
    print(f"  Max mismatch: {max_mismatch_pct}%")

    # Leer ambos archivos
    print(f"\n  Leyendo R1...")
    seqs_r1 = leer_fasta(ruta_r1)
    print(f"    {len(seqs_r1):,} lecturas")

    print(f"  Leyendo R2...")
    seqs_r2 = leer_fasta(ruta_r2)
    print(f"    {len(seqs_r2):,} lecturas")

    # Encontrar pares
    ids_comunes = set(seqs_r1.keys()) & set(seqs_r2.keys())
    ids_solo_r1 = set(seqs_r1.keys()) - set(seqs_r2.keys())

    print(f"\n  Pares encontrados: {len(ids_comunes):,}")
    print(f"  Solo en R1 (sin pareja): {len(ids_solo_r1):,}")

    # Merge
    total_merged = 0
    total_sin_solapamiento = 0
    total_solo_r1 = 0
    longitudes_merged = []
    identidades = []

    with open(ruta_salida, 'w') as salida:
        # Procesar pares
        for i, read_id in enumerate(sorted(ids_comunes, key=int), 1):
            r1 = seqs_r1[read_id]
            r2 = seqs_r2[read_id]
            r2_rc = reverse_complement(r2)

            pos, identidad = encontrar_solapamiento(
                r1, r2_rc, min_solapamiento, max_mismatch_pct
            )

            if pos >= 0:
                merged = merge_par(r1, r2_rc, pos)
                total_merged += 1
                identidades.append(identidad)
                etiqueta = "merged"
            else:
                merged = r1  # Sin solapamiento, usar solo R1
                total_sin_solapamiento += 1
                etiqueta = "r1_only"

            longitudes_merged.append(len(merged))
            salida.write(f">read_{read_id} {etiqueta} len={len(merged)}\n")
            salida.write(f"{merged}\n")

            if i % 500 == 0:
                sys.stdout.write(f"\r  Procesando pares: {i:,}/{len(ids_comunes):,}")
                sys.stdout.flush()

        # Agregar lecturas sin pareja (solo R1)
        for read_id in sorted(ids_solo_r1, key=int):
            r1 = seqs_r1[read_id]
            salida.write(f">read_{read_id} unpaired len={len(r1)}\n")
            salida.write(f"{r1}\n")
            total_solo_r1 += 1
            longitudes_merged.append(len(r1))

    total_secuencias = total_merged + total_sin_solapamiento + total_solo_r1

    # Estadisticas
    print(f"\r  Procesadas: {len(ids_comunes):,} pares + {total_solo_r1:,} sin pareja")
    print(f"\n  RESULTADOS DEL MERGE:")
    print(f"  {'-' * 50}")
    print(f"    Pares fusionados:          {total_merged:>8,}")
    if identidades:
        print(f"    Identidad promedio solape:  {sum(identidades)/len(identidades):>7.1f}%")
    print(f"    Pares sin solapamiento:    {total_sin_solapamiento:>8,}  (se uso solo R1)")
    print(f"    Lecturas sin pareja:       {total_solo_r1:>8,}  (solo R1)")
    print(f"    {'-' * 50}")
    print(f"    TOTAL en archivo final:    {total_secuencias:>8,} secuencias")

    if longitudes_merged:
        print(f"\n    Longitud promedio: {sum(longitudes_merged)/len(longitudes_merged):.0f} bp")
        print(f"    Longitud minima:  {min(longitudes_merged)} bp")
        print(f"    Longitud maxima:  {max(longitudes_merged)} bp")

    print(f"\n  Archivo guardado: {ruta_salida}")
    print(f"  Formato: FASTA (compatible con MEGA, Geneious, BioEdit, etc.)")

    return {
        "total": total_secuencias,
        "merged": total_merged,
        "sin_solapamiento": total_sin_solapamiento,
        "solo_r1": total_solo_r1,
    }


if __name__ == "__main__":
    _dir = os.path.dirname(os.path.abspath(__file__))
    carpeta_fasta = os.path.join(_dir, "RESULTADOS", "04_fasta_final")

    ruta_r1 = os.path.join(carpeta_fasta, "SRR13558497_1_limpio.fasta")
    ruta_r2 = os.path.join(carpeta_fasta, "SRR13558497_2_limpio.fasta")
    ruta_salida = os.path.join(_dir, "RESULTADOS", "secuencias_merged.fasta")

    if not os.path.exists(ruta_r1):
        print(f"No se encontro R1: {ruta_r1}")
        print("Ejecuta primero: python 04_pipeline.py")
        sys.exit(1)

    if not os.path.exists(ruta_r2):
        print(f"No se encontro R2: {ruta_r2}")
        print("Ejecuta primero: python 04_pipeline.py")
        sys.exit(1)

    stats = merge_paired_end(ruta_r1, ruta_r2, ruta_salida)

    print(f"\n{'=' * 60}")
    print(f"  Para abrir en MEGA:")
    print(f"    1. Abre MEGA")
    print(f"    2. File > Open a File/Session")
    print(f"    3. Selecciona: secuencias_merged.fasta")
    print(f"    4. MEGA lo detectara como formato FASTA automaticamente")
    print(f"{'=' * 60}")
