"""
02 - Control de Calidad de archivos FASTQ
==========================================
Este modulo lee archivos FASTQ en STREAMING (sin cargar todo en memoria)
y genera un reporte de calidad similar a FastQC, pero hecho por nosotros.

Que aprenderemos:
- Leer archivos FASTQ comprimidos (gzip) en streaming
- Entender los Phred quality scores
- Calcular estadisticas de calidad usando NumPy (vectorizado = rapido)
- Generar graficos informativos con matplotlib

Phred Quality Score:
  Q = -10 * log10(P_error)
  Q10  = 1 en 10 bases es error     (90% precision)
  Q20  = 1 en 100 bases es error    (99% precision)
  Q30  = 1 en 1000 bases es error   (99.9% precision)  <- minimo aceptable
  Q40  = 1 en 10000 bases es error  (99.99% precision)

  En FASTQ, el score se codifica como: caracter ASCII - 33 = Phred score
  Ejemplo: 'F' = ASCII 70 - 33 = Phred 37
"""

import gzip
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Para generar graficos sin ventana (funciona en servidores)
import matplotlib.pyplot as plt
from collections import Counter


def leer_fastq_streaming(ruta_archivo):
    """
    Lee un archivo FASTQ (comprimido o no) en STREAMING.

    Streaming significa que leemos de a una lectura a la vez,
    sin cargar todo el archivo en memoria. Esto nos permite
    procesar archivos de cualquier tamano.

    Yields:
        tupla: (id, secuencia, calidad) para cada lectura
    """
    # Detectar si esta comprimido con gzip
    abrir = gzip.open if ruta_archivo.endswith('.gz') else open

    with abrir(ruta_archivo, 'rt') as f:
        while True:
            # Cada lectura FASTQ son exactamente 4 lineas
            linea_id = f.readline().rstrip()       # @identificador
            linea_seq = f.readline().rstrip()      # secuencia ATGC
            linea_sep = f.readline().rstrip()      # + (separador)
            linea_qual = f.readline().rstrip()     # quality scores

            # Si no hay mas lineas, terminamos
            if not linea_id:
                break

            yield linea_id[1:], linea_seq, linea_qual  # [1:] quita el @


def calidad_a_phred(cadena_calidad):
    """
    Convierte una cadena de calidad FASTQ a valores Phred numericos.

    Ejemplo: 'FFC' -> [37, 37, 34]

    Usamos NumPy para hacer esto de forma VECTORIZADA:
    en vez de un loop caracter por caracter, convertimos toda la
    cadena de una vez. Esto es ~100x mas rapido.
    """
    # np.frombuffer convierte bytes a array de enteros de una sola vez
    return np.frombuffer(cadena_calidad.encode('ascii'), dtype=np.uint8) - 33


def generar_reporte_calidad(ruta_fastq, carpeta_salida="REPORTES"):
    """
    Genera un reporte completo de calidad para un archivo FASTQ.

    Calcula:
    1. Estadisticas generales (total reads, longitudes)
    2. Calidad promedio por posicion (como FastQC)
    3. Distribucion de calidad promedio por lectura
    4. Composicion de nucleotidos por posicion
    5. Contenido GC por lectura
    """
    nombre_archivo = os.path.basename(ruta_fastq)
    print(f"\nAnalizando: {nombre_archivo}")
    print("=" * 60)

    # --- Acumuladores (se actualizan en streaming) ---
    total_lecturas = 0
    longitudes = []
    calidades_promedio = []  # calidad promedio de cada lectura
    contenido_gc = []        # porcentaje GC de cada lectura

    # Para calidad por posicion: usamos listas que crecen dinamicamente
    max_longitud = 0
    suma_calidad_por_pos = []   # suma acumulada de calidad en cada posicion
    conteo_por_pos = []         # cuantas lecturas cubren cada posicion

    # Conteo de nucleotidos por posicion
    conteo_bases_por_pos = {'A': [], 'T': [], 'G': [], 'C': [], 'N': []}

    # Conteo global de nucleotidos
    conteo_global = Counter()

    # --- Procesamiento en streaming ---
    print("Leyendo lecturas en streaming...")

    for read_id, secuencia, calidad in leer_fastq_streaming(ruta_fastq):
        total_lecturas += 1
        longitud = len(secuencia)
        longitudes.append(longitud)

        # Convertir calidad a numeros Phred (vectorizado con NumPy)
        phred = calidad_a_phred(calidad)
        calidades_promedio.append(float(np.mean(phred)))

        # Contenido GC de esta lectura
        gc = (secuencia.count('G') + secuencia.count('C')) / longitud * 100
        contenido_gc.append(gc)

        # Conteo global
        conteo_global.update(secuencia)

        # Expandir arrays si esta lectura es mas larga que las anteriores
        if longitud > max_longitud:
            for _ in range(longitud - max_longitud):
                suma_calidad_por_pos.append(0.0)
                conteo_por_pos.append(0)
                for base in conteo_bases_por_pos:
                    conteo_bases_por_pos[base].append(0)
            max_longitud = longitud

        # Acumular calidad por posicion
        for i, q in enumerate(phred):
            suma_calidad_por_pos[i] += q
            conteo_por_pos[i] += 1

        # Acumular bases por posicion
        for i, base in enumerate(secuencia):
            if base in conteo_bases_por_pos:
                conteo_bases_por_pos[base][i] += 1

        # Progreso cada 1000 lecturas
        if total_lecturas % 1000 == 0:
            sys.stdout.write(f"\r  Procesadas: {total_lecturas:,} lecturas")
            sys.stdout.flush()

    print(f"\r  Procesadas: {total_lecturas:,} lecturas - COMPLETO")

    # --- Calcular estadisticas finales ---
    longitudes = np.array(longitudes)
    calidades_promedio = np.array(calidades_promedio)
    contenido_gc = np.array(contenido_gc)

    # Calidad promedio por posicion
    calidad_por_pos = np.array([
        suma_calidad_por_pos[i] / conteo_por_pos[i] if conteo_por_pos[i] > 0 else 0
        for i in range(max_longitud)
    ])

    # --- Imprimir resumen ---
    print(f"\n{'RESUMEN GENERAL':^60}")
    print("-" * 60)
    print(f"  Total de lecturas:     {total_lecturas:>12,}")
    print(f"  Total de bases:        {int(np.sum(longitudes)):>12,}")
    print(f"  Longitud minima:       {int(np.min(longitudes)):>12}")
    print(f"  Longitud maxima:       {int(np.max(longitudes)):>12}")
    print(f"  Longitud promedio:     {np.mean(longitudes):>12.1f}")
    print(f"  Calidad promedio:      {np.mean(calidades_promedio):>12.1f} (Phred)")
    print(f"  Contenido GC promedio: {np.mean(contenido_gc):>11.1f}%")
    print()

    # Conteo de nucleotidos
    total_bases = sum(conteo_global.values())
    print(f"{'COMPOSICION DE NUCLEOTIDOS':^60}")
    print("-" * 60)
    for base in ['A', 'T', 'G', 'C', 'N']:
        n = conteo_global.get(base, 0)
        pct = n / total_bases * 100
        print(f"  {base}: {n:>10,} ({pct:5.2f}%)")

    # Distribucion de calidad
    print()
    print(f"{'DISTRIBUCION DE CALIDAD':^60}")
    print("-" * 60)
    rangos = [
        (0, 10, "Muy mala (Q<10)"),
        (10, 20, "Mala (Q10-Q20)"),
        (20, 30, "Aceptable (Q20-Q30)"),
        (30, 40, "Buena (Q30-Q40)"),
        (40, 50, "Excelente (Q>=40)"),
    ]
    for q_min, q_max, etiqueta in rangos:
        n = np.sum((calidades_promedio >= q_min) & (calidades_promedio < q_max))
        pct = n / total_lecturas * 100
        barra = "#" * int(pct / 2)
        print(f"  {etiqueta:25s}: {n:6,} ({pct:5.1f}%) {barra}")

    # --- Generar graficos ---
    print(f"\nGenerando graficos...")
    os.makedirs(carpeta_salida, exist_ok=True)
    prefijo = os.path.splitext(nombre_archivo.replace('.gz', ''))[0]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f'Reporte de Calidad: {nombre_archivo}', fontsize=14, fontweight='bold')

    # Grafico 1: Calidad por posicion (como FastQC)
    ax = axes[0, 0]
    posiciones = np.arange(1, max_longitud + 1)
    colores = np.where(calidad_por_pos >= 30, '#2ecc71',
                       np.where(calidad_por_pos >= 20, '#f39c12', '#e74c3c'))
    ax.bar(posiciones, calidad_por_pos, color=colores, width=1.0)
    ax.axhline(y=30, color='green', linestyle='--', alpha=0.7, label='Q30 (buena)')
    ax.axhline(y=20, color='orange', linestyle='--', alpha=0.7, label='Q20 (aceptable)')
    ax.set_xlabel('Posicion en la lectura (bp)')
    ax.set_ylabel('Calidad Phred promedio')
    ax.set_title('Calidad por posicion')
    ax.legend(fontsize=8)
    ax.set_ylim(0, 42)

    # Grafico 2: Distribucion de calidad promedio por lectura
    ax = axes[0, 1]
    ax.hist(calidades_promedio, bins=50, color='#3498db', edgecolor='white', alpha=0.8)
    ax.axvline(x=30, color='green', linestyle='--', label='Q30')
    ax.axvline(x=20, color='orange', linestyle='--', label='Q20')
    ax.set_xlabel('Calidad Phred promedio')
    ax.set_ylabel('Numero de lecturas')
    ax.set_title('Distribucion de calidad por lectura')
    ax.legend(fontsize=8)

    # Grafico 3: Composicion de bases por posicion
    ax = axes[1, 0]
    for base, color in [('A', '#e74c3c'), ('T', '#3498db'), ('G', '#2ecc71'), ('C', '#f39c12')]:
        proporciones = np.array([
            conteo_bases_por_pos[base][i] / conteo_por_pos[i] * 100
            if conteo_por_pos[i] > 0 else 0
            for i in range(max_longitud)
        ])
        ax.plot(posiciones, proporciones, label=base, color=color, alpha=0.8)
    ax.set_xlabel('Posicion en la lectura (bp)')
    ax.set_ylabel('Porcentaje (%)')
    ax.set_title('Composicion de bases por posicion')
    ax.legend(fontsize=8)
    ax.set_ylim(0, 50)

    # Grafico 4: Distribucion de contenido GC
    ax = axes[1, 1]
    ax.hist(contenido_gc, bins=50, color='#9b59b6', edgecolor='white', alpha=0.8)
    ax.axvline(x=np.mean(contenido_gc), color='red', linestyle='--',
               label=f'Media: {np.mean(contenido_gc):.1f}%')
    ax.set_xlabel('Contenido GC (%)')
    ax.set_ylabel('Numero de lecturas')
    ax.set_title('Distribucion de contenido GC')
    ax.legend(fontsize=8)

    plt.tight_layout()
    ruta_grafico = os.path.join(carpeta_salida, f"{prefijo}_calidad.png")
    plt.savefig(ruta_grafico, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Grafico guardado: {ruta_grafico}")

    # Retornar estadisticas para uso en el pipeline
    return {
        "archivo": nombre_archivo,
        "total_lecturas": total_lecturas,
        "total_bases": int(np.sum(longitudes)),
        "longitud_min": int(np.min(longitudes)),
        "longitud_max": int(np.max(longitudes)),
        "longitud_promedio": float(np.mean(longitudes)),
        "calidad_promedio": float(np.mean(calidades_promedio)),
        "contenido_gc": float(np.mean(contenido_gc)),
        "calidad_por_posicion": calidad_por_pos,
        "lecturas_q30_pct": float(np.sum(calidades_promedio >= 30) / total_lecturas * 100),
    }


# --- Ejecucion principal ---
if __name__ == "__main__":
    carpeta_data = os.path.join(os.path.dirname(__file__), "DATA")
    carpeta_reportes = os.path.join(os.path.dirname(__file__), "REPORTES")

    print("=" * 60)
    print("CONTROL DE CALIDAD DE ARCHIVOS FASTQ")
    print("(Similar a FastQC, pero hecho en Python)")
    print("=" * 60)

    # Analizar ambos archivos (forward y reverse)
    archivos_fastq = [
        os.path.join(carpeta_data, "SRR13558497_1.fastq.gz"),
        os.path.join(carpeta_data, "SRR13558497_2.fastq.gz"),
    ]

    resultados = []
    for archivo in archivos_fastq:
        if os.path.exists(archivo):
            stats = generar_reporte_calidad(archivo, carpeta_reportes)
            resultados.append(stats)
        else:
            print(f"\n[ADVERTENCIA] No se encontro: {archivo}")
            print("  Ejecuta primero: python 00_descargar_datos.py")

    # Resumen comparativo
    if len(resultados) == 2:
        print(f"\n{'COMPARACION FORWARD vs REVERSE':^60}")
        print("=" * 60)
        print(f"{'Metrica':<25} {'Forward (R1)':>15} {'Reverse (R2)':>15}")
        print("-" * 60)
        for campo, etiqueta, fmt in [
            ("total_lecturas", "Total lecturas", ","),
            ("longitud_promedio", "Longitud promedio", ".1f"),
            ("calidad_promedio", "Calidad promedio", ".1f"),
            ("contenido_gc", "Contenido GC (%)", ".1f"),
            ("lecturas_q30_pct", "Lecturas >= Q30 (%)", ".1f"),
        ]:
            v1 = resultados[0][campo]
            v2 = resultados[1][campo]
            print(f"  {etiqueta:<23} {v1:>15{fmt}} {v2:>15{fmt}}")

        print()
        print("Nota: Es normal que las lecturas Reverse (R2) tengan")
        print("calidad ligeramente menor que las Forward (R1).")
        print("Esto se debe a la quimica de secuenciacion de Illumina.")
