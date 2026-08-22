"""
03 - Limpieza (Trimming) de lecturas FASTQ
=============================================
Este modulo limpia las lecturas de baja calidad, similar a lo que hacen
herramientas como fastp o Trimmomatic, pero implementado en Python.

Operaciones de limpieza:
1. Trimming por calidad: recortar bases de baja calidad desde los extremos
2. Filtrado por longitud: descartar lecturas muy cortas
3. Filtrado por calidad promedio: descartar lecturas con calidad general baja
4. Filtrado de N: descartar lecturas con demasiadas bases indeterminadas

Algoritmo de trimming por calidad (sliding window):
  Recorremos la lectura con una "ventana deslizante" de N bases.
  Si la calidad promedio de la ventana cae por debajo del umbral,
  cortamos la lectura en ese punto. Esto es lo que hace Trimmomatic.

Rendimiento:
  Usa NumPy para operaciones vectorizadas sobre quality scores.
  Usa multiprocessing para procesar multiples archivos en paralelo.
"""

import gzip
import os
import sys
import numpy as np
from multiprocessing import Pool, cpu_count


# --- Configuracion de limpieza ---
CONFIG_LIMPIEZA = {
    "calidad_minima": 20,         # Phred score minimo aceptable
    "ventana_tamano": 4,          # Tamano de la ventana deslizante (bases)
    "ventana_calidad": 20,        # Calidad minima promedio en la ventana
    "longitud_minima": 50,        # Descartar lecturas mas cortas que esto
    "max_n_pct": 0.0,             # No permitir N en secuencias finales
    "calidad_promedio_min": 15,   # Calidad promedio minima de toda la lectura
    "recorte_inicio": 0,          # Bases a recortar del inicio (headcrop)
    "recorte_final": 0,           # Bases a recortar del final (tailcrop)
}


def calidad_a_phred(cadena_calidad):
    """Convierte cadena de calidad a array NumPy de Phred scores."""
    return np.frombuffer(cadena_calidad.encode('ascii'), dtype=np.uint8) - 33


def phred_a_calidad(phred_array):
    """Convierte array de Phred scores a cadena de calidad."""
    return (phred_array + 33).astype(np.uint8).tobytes().decode('ascii')


def trim_por_calidad(secuencia, calidad_str, config):
    """
    Recorta bases de baja calidad desde ambos extremos de la lectura.

    Algoritmo (ventana deslizante / sliding window):
    1. Empezamos desde el inicio de la lectura
    2. Tomamos una ventana de N bases
    3. Si la calidad promedio de la ventana < umbral, avanzamos 1 base
    4. Cuando encontramos una ventana buena, ese es nuestro punto de inicio
    5. Repetimos desde el final hacia atras para encontrar el punto de corte final

    Este es el mismo algoritmo que usa Trimmomatic (SLIDINGWINDOW).
    """
    phred = calidad_a_phred(calidad_str)
    longitud = len(phred)
    ventana = config["ventana_tamano"]
    umbral = config["ventana_calidad"]

    # Recorte fijo del inicio y final (si se configuro)
    inicio = config["recorte_inicio"]
    fin = longitud - config["recorte_final"]

    if fin <= inicio:
        return "", ""

    # Trimming desde el inicio con ventana deslizante
    while inicio <= fin - ventana:
        media_ventana = np.mean(phred[inicio:inicio + ventana])
        if media_ventana >= umbral:
            break
        inicio += 1

    # Trimming desde el final con ventana deslizante
    while fin > inicio + ventana:
        media_ventana = np.mean(phred[fin - ventana:fin])
        if media_ventana >= umbral:
            break
        fin -= 1

    # Aplicar recorte
    sec_recortada = secuencia[inicio:fin]
    cal_recortada = calidad_str[inicio:fin]

    return sec_recortada, cal_recortada


def pasa_filtros(secuencia, calidad_str, config):
    """
    Verifica si una lectura (ya recortada) pasa todos los filtros de calidad.

    Returns:
        tuple: (pasa: bool, razon: str o None)
    """
    longitud = len(secuencia)

    # Filtro 1: Longitud minima
    if longitud < config["longitud_minima"]:
        return False, "longitud"

    # Filtro 2: Porcentaje maximo de N
    n_count = secuencia.count('N')
    if longitud > 0 and (n_count / longitud * 100) > config["max_n_pct"]:
        return False, "N_excesivas"

    # Filtro 3: Calidad promedio minima
    phred = calidad_a_phred(calidad_str)
    if np.mean(phred) < config["calidad_promedio_min"]:
        return False, "calidad_baja"

    return True, None


def limpiar_archivo_fastq(ruta_entrada, ruta_salida, config=None):
    """
    Limpia un archivo FASTQ completo en streaming.

    Lee de a una lectura, aplica trimming y filtros, y escribe
    las lecturas que pasan a un nuevo archivo.

    Args:
        ruta_entrada: Archivo FASTQ de entrada (.fastq.gz)
        ruta_salida: Archivo FASTQ de salida (limpio)
        config: Diccionario de configuracion (usa CONFIG_LIMPIEZA por defecto)

    Returns:
        dict: Estadisticas de la limpieza
    """
    if config is None:
        config = CONFIG_LIMPIEZA

    nombre = os.path.basename(ruta_entrada)
    print(f"\nLimpiando: {nombre}")
    print(f"  Configuracion:")
    print(f"    Ventana: {config['ventana_tamano']} bases, calidad >= {config['ventana_calidad']}")
    print(f"    Longitud minima: {config['longitud_minima']} bp")
    print(f"    Calidad promedio minima: {config['calidad_promedio_min']}")
    print(f"    Maximo N: {config['max_n_pct']}%")

    # Contadores
    total = 0
    conservadas = 0
    descartadas_por = {"longitud": 0, "N_excesivas": 0, "calidad_baja": 0}
    bases_antes = 0
    bases_despues = 0

    # Abrir entrada y salida
    abrir_entrada = gzip.open if ruta_entrada.endswith('.gz') else open
    abrir_salida = gzip.open if ruta_salida.endswith('.gz') else open

    with abrir_entrada(ruta_entrada, 'rt') as entrada, \
         abrir_salida(ruta_salida, 'wt') as salida:

        while True:
            # Leer 4 lineas (una lectura FASTQ)
            linea_id = entrada.readline().rstrip()
            linea_seq = entrada.readline().rstrip()
            linea_sep = entrada.readline().rstrip()
            linea_qual = entrada.readline().rstrip()

            if not linea_id:
                break

            total += 1
            bases_antes += len(linea_seq)

            # Paso 1: Trimming por calidad
            seq_trim, qual_trim = trim_por_calidad(linea_seq, linea_qual, config)

            # Paso 2: Aplicar filtros
            if not seq_trim:
                descartadas_por["longitud"] += 1
                continue

            pasa, razon = pasa_filtros(seq_trim, qual_trim, config)

            if pasa:
                # Escribir lectura limpia
                salida.write(f"{linea_id}\n")
                salida.write(f"{seq_trim}\n")
                salida.write(f"+\n")
                salida.write(f"{qual_trim}\n")
                conservadas += 1
                bases_despues += len(seq_trim)
            else:
                descartadas_por[razon] += 1

            # Progreso
            if total % 1000 == 0:
                sys.stdout.write(f"\r  Procesadas: {total:,} | Conservadas: {conservadas:,} | Descartadas: {total - conservadas:,}")
                sys.stdout.flush()

    pct_conservadas = conservadas / total * 100 if total > 0 else 0
    pct_bases = bases_despues / bases_antes * 100 if bases_antes > 0 else 0

    print(f"\r  Procesadas: {total:,} | Conservadas: {conservadas:,} | Descartadas: {total - conservadas:,}")
    print()
    print(f"  RESULTADOS:")
    print(f"    Lecturas entrada:     {total:>10,}")
    print(f"    Lecturas conservadas: {conservadas:>10,} ({pct_conservadas:.1f}%)")
    print(f"    Bases entrada:        {bases_antes:>10,}")
    print(f"    Bases despues:        {bases_despues:>10,} ({pct_bases:.1f}%)")
    print(f"    Descartadas por:")
    for razon, n in descartadas_por.items():
        if n > 0:
            print(f"      {razon:20s}: {n:>6,}")

    return {
        "archivo": nombre,
        "total": total,
        "conservadas": conservadas,
        "pct_conservadas": pct_conservadas,
        "bases_antes": bases_antes,
        "bases_despues": bases_despues,
        "descartadas_por": descartadas_por,
    }


def convertir_a_fasta(ruta_fastq, ruta_fasta):
    """
    Convierte un archivo FASTQ limpio a formato FASTA.

    FASTA es el formato final que usaremos para el analisis
    (no necesita quality scores porque ya limpiamos).
    """
    nombre = os.path.basename(ruta_fastq)
    print(f"\nConvirtiendo a FASTA: {nombre}")

    abrir = gzip.open if ruta_fastq.endswith('.gz') else open
    total = 0

    with abrir(ruta_fastq, 'rt') as entrada, open(ruta_fasta, 'w') as salida:
        while True:
            linea_id = entrada.readline().rstrip()
            linea_seq = entrada.readline().rstrip()
            linea_sep = entrada.readline().rstrip()
            linea_qual = entrada.readline().rstrip()

            if not linea_id:
                break

            # FASTQ @id -> FASTA >id
            salida.write(f">{linea_id[1:]}\n")
            salida.write(f"{linea_seq}\n")
            total += 1

    print(f"  {total:,} secuencias escritas en: {ruta_fasta}")
    return total


# --- Ejecucion principal ---
if __name__ == "__main__":
    carpeta_data = os.path.join(os.path.dirname(__file__), "DATA")
    carpeta_limpio = os.path.join(os.path.dirname(__file__), "DATA", "limpio")
    os.makedirs(carpeta_limpio, exist_ok=True)

    print("=" * 60)
    print("LIMPIEZA DE LECTURAS FASTQ")
    print("(Similar a fastp/Trimmomatic, hecho en Python)")
    print("=" * 60)
    print(f"CPUs disponibles: {cpu_count()}")

    # Limpiar ambos archivos
    archivos = [
        ("SRR13558497_1.fastq.gz", "SRR13558497_1_limpio.fastq.gz"),
        ("SRR13558497_2.fastq.gz", "SRR13558497_2_limpio.fastq.gz"),
    ]

    resultados = []
    for entrada_nombre, salida_nombre in archivos:
        ruta_entrada = os.path.join(carpeta_data, entrada_nombre)
        ruta_salida = os.path.join(carpeta_limpio, salida_nombre)

        if os.path.exists(ruta_entrada):
            stats = limpiar_archivo_fastq(ruta_entrada, ruta_salida)
            resultados.append(stats)

            # Convertir a FASTA
            ruta_fasta = ruta_salida.replace('.fastq.gz', '.fasta')
            convertir_a_fasta(ruta_salida, ruta_fasta)
        else:
            print(f"\n[ADVERTENCIA] No encontrado: {ruta_entrada}")

    # Resumen final
    if resultados:
        print(f"\n{'RESUMEN DE LIMPIEZA':^60}")
        print("=" * 60)
        for r in resultados:
            print(f"  {r['archivo']}:")
            print(f"    {r['conservadas']:,}/{r['total']:,} lecturas conservadas ({r['pct_conservadas']:.1f}%)")
        print()
        print("Archivos limpios guardados en: DATA/limpio/")
        print("Siguiente paso: python 02_control_calidad.py (con archivos limpios)")
        print("para comparar calidad antes/despues")
