"""
05 - Analisis de Composicion de Secuencias
============================================
Analiza la composicion de nucleotidos de las secuencias limpias.

Que aprenderemos:
- Contenido GC y su importancia biologica
- Regla de Chargaff
- Frecuencia de dinucleotidos (pares de bases consecutivas)
- Visualizaciones informativas

Funciona con:
- El archivo FASTA original (sequence.fasta de GenBank)
- Los archivos FASTA generados por nuestro pipeline
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from Bio import SeqIO
from Bio.SeqUtils import gc_fraction
from collections import Counter


def analizar_secuencia(registro):
    """Analiza una secuencia individual y retorna estadisticas."""
    seq = str(registro.seq).upper()
    longitud = len(seq)

    conteo = Counter(seq)
    gc = gc_fraction(registro.seq) * 100

    # Frecuencia de dinucleotidos (pares consecutivos como AA, AT, AG, etc.)
    dinucleotidos = Counter()
    for i in range(len(seq) - 1):
        di = seq[i:i+2]
        if 'N' not in di:
            dinucleotidos[di] += 1

    return {
        "id": registro.id,
        "descripcion": registro.description,
        "longitud": longitud,
        "conteo": conteo,
        "gc": gc,
        "dinucleotidos": dinucleotidos,
        "secuencia": seq,
    }


def gc_por_ventana(secuencia, tamano_ventana=50):
    """
    Calcula el contenido GC en ventanas deslizantes a lo largo de la secuencia.

    Esto permite ver regiones ricas en GC vs ricas en AT.
    Ejemplo: si tenemos AAAAGGGCCC, con ventana=5:
      AAAAG -> 20% GC
      AAAGC -> 40% GC
      AAGCC -> 60% GC
      etc.
    """
    gc_values = []
    posiciones = []
    for i in range(0, len(secuencia) - tamano_ventana + 1, tamano_ventana // 2):
        ventana = secuencia[i:i + tamano_ventana]
        gc = (ventana.count('G') + ventana.count('C')) / len(ventana) * 100
        gc_values.append(gc)
        posiciones.append(i + tamano_ventana // 2)
    return posiciones, gc_values


def analizar_archivo_fasta(ruta_fasta, carpeta_salida="REPORTES"):
    """Analiza todas las secuencias en un archivo FASTA."""
    nombre = os.path.basename(ruta_fasta)
    print(f"\nAnalizando: {nombre}")
    print("=" * 60)

    registros = list(SeqIO.parse(ruta_fasta, "fasta"))
    print(f"  Secuencias encontradas: {len(registros)}")

    if not registros:
        print("  [ADVERTENCIA] Archivo vacio")
        return

    # Analizar cada secuencia
    resultados = [analizar_secuencia(r) for r in registros]

    # Si es una sola secuencia (como el FASTA original), analisis detallado
    if len(registros) == 1:
        _reporte_secuencia_individual(resultados[0], carpeta_salida, nombre)
    else:
        _reporte_multiple_secuencias(resultados, carpeta_salida, nombre)

    return resultados


def _reporte_secuencia_individual(stats, carpeta_salida, nombre_archivo):
    """Reporte detallado para una sola secuencia."""
    print(f"\n  ID: {stats['id']}")
    print(f"  Descripcion: {stats['descripcion']}")
    print(f"  Longitud: {stats['longitud']:,} bp")
    print()

    # Composicion de nucleotidos
    print(f"  {'COMPOSICION DE NUCLEOTIDOS':^50}")
    print(f"  {'-'*50}")
    for base in ['A', 'T', 'G', 'C', 'N']:
        n = stats['conteo'].get(base, 0)
        pct = n / stats['longitud'] * 100
        barra = "#" * int(pct)
        print(f"    {base}: {n:>6,} ({pct:5.2f}%) {barra}")

    print(f"\n  Contenido GC: {stats['gc']:.2f}%")

    # Regla de Chargaff
    a = stats['conteo'].get('A', 0)
    t = stats['conteo'].get('T', 0)
    g = stats['conteo'].get('G', 0)
    c = stats['conteo'].get('C', 0)
    print(f"\n  Regla de Chargaff (A/T y G/C deberian ser ~1.0 en doble cadena):")
    if t > 0:
        print(f"    A/T = {a/t:.3f}")
    if c > 0:
        print(f"    G/C = {g/c:.3f}")

    # Top dinucleotidos
    print(f"\n  TOP 10 DINUCLEOTIDOS:")
    print(f"  {'-'*40}")
    total_di = sum(stats['dinucleotidos'].values())
    for di, n in stats['dinucleotidos'].most_common(10):
        pct = n / total_di * 100
        print(f"    {di}: {n:>5,} ({pct:4.1f}%)")

    # Graficos
    os.makedirs(carpeta_salida, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    prefijo = nombre_archivo.replace('.fasta', '')
    fig.suptitle(f'Analisis de Composicion: {stats["id"]}', fontsize=14, fontweight='bold')

    # 1. Composicion de nucleotidos (pastel)
    ax = axes[0, 0]
    bases = ['A', 'T', 'G', 'C']
    valores = [stats['conteo'].get(b, 0) for b in bases]
    colores = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12']
    ax.pie(valores, labels=bases, colors=colores, autopct='%1.1f%%', startangle=90)
    ax.set_title('Composicion de nucleotidos')

    # 2. Contenido GC por ventana
    ax = axes[0, 1]
    posiciones, gc_vals = gc_por_ventana(stats['secuencia'], tamano_ventana=50)
    ax.plot(posiciones, gc_vals, color='#9b59b6', linewidth=1)
    ax.axhline(y=stats['gc'], color='red', linestyle='--', label=f'Media: {stats["gc"]:.1f}%')
    ax.fill_between(posiciones, gc_vals, alpha=0.3, color='#9b59b6')
    ax.set_xlabel('Posicion (bp)')
    ax.set_ylabel('Contenido GC (%)')
    ax.set_title('Contenido GC por ventana (50 bp)')
    ax.legend(fontsize=8)

    # 3. Frecuencia de dinucleotidos
    ax = axes[1, 0]
    todos_di = [''.join([b1, b2]) for b1 in 'ATGC' for b2 in 'ATGC']
    di_vals = [stats['dinucleotidos'].get(d, 0) for d in todos_di]
    di_pcts = [v / sum(di_vals) * 100 if sum(di_vals) > 0 else 0 for v in di_vals]
    colores_di = plt.cm.viridis(np.linspace(0, 1, 16))
    ax.bar(range(16), di_pcts, color=colores_di)
    ax.set_xticks(range(16))
    ax.set_xticklabels(todos_di, rotation=45, fontsize=8)
    ax.set_ylabel('Frecuencia (%)')
    ax.set_title('Frecuencia de dinucleotidos')

    # 4. Mapa de calor de dinucleotidos
    ax = axes[1, 1]
    matriz = np.zeros((4, 4))
    for i, b1 in enumerate('ATGC'):
        for j, b2 in enumerate('ATGC'):
            di = b1 + b2
            matriz[i, j] = stats['dinucleotidos'].get(di, 0) / total_di * 100 if total_di > 0 else 0
    im = ax.imshow(matriz, cmap='YlOrRd')
    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xticklabels(list('ATGC'))
    ax.set_yticklabels(list('ATGC'))
    ax.set_xlabel('Segunda base')
    ax.set_ylabel('Primera base')
    ax.set_title('Mapa de calor de dinucleotidos (%)')
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f'{matriz[i,j]:.1f}', ha='center', va='center', fontsize=9)
    plt.colorbar(im, ax=ax, shrink=0.8)

    plt.tight_layout()
    ruta = os.path.join(carpeta_salida, f"{prefijo}_composicion.png")
    plt.savefig(ruta, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  Grafico guardado: {ruta}")


def _reporte_multiple_secuencias(resultados, carpeta_salida, nombre_archivo):
    """Reporte resumido para multiples secuencias (output del pipeline)."""
    longitudes = [r['longitud'] for r in resultados]
    gcs = [r['gc'] for r in resultados]

    print(f"\n  {'ESTADISTICAS GLOBALES':^50}")
    print(f"  {'-'*50}")
    print(f"    Total secuencias: {len(resultados):,}")
    print(f"    Longitud promedio: {np.mean(longitudes):.1f} bp")
    print(f"    Longitud min/max: {min(longitudes)} / {max(longitudes)} bp")
    print(f"    GC promedio: {np.mean(gcs):.1f}%")
    print(f"    GC min/max: {min(gcs):.1f}% / {max(gcs):.1f}%")

    # Conteo global de nucleotidos
    conteo_total = Counter()
    for r in resultados:
        conteo_total.update(r['conteo'])

    total_bases = sum(conteo_total.values())
    print(f"\n  Composicion global:")
    for base in ['A', 'T', 'G', 'C', 'N']:
        n = conteo_total.get(base, 0)
        pct = n / total_bases * 100
        print(f"    {base}: {n:>10,} ({pct:5.2f}%)")

    # Graficos
    os.makedirs(carpeta_salida, exist_ok=True)
    prefijo = nombre_archivo.replace('.fasta', '')

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f'Composicion: {nombre_archivo} ({len(resultados):,} secuencias)', fontsize=12)

    ax = axes[0]
    ax.hist(gcs, bins=30, color='#9b59b6', edgecolor='white', alpha=0.8)
    ax.axvline(x=np.mean(gcs), color='red', linestyle='--', label=f'Media: {np.mean(gcs):.1f}%')
    ax.set_xlabel('Contenido GC (%)')
    ax.set_ylabel('Numero de secuencias')
    ax.set_title('Distribucion de contenido GC')
    ax.legend()

    ax = axes[1]
    ax.hist(longitudes, bins=30, color='#3498db', edgecolor='white', alpha=0.8)
    ax.axvline(x=np.mean(longitudes), color='red', linestyle='--', label=f'Media: {np.mean(longitudes):.0f} bp')
    ax.set_xlabel('Longitud (bp)')
    ax.set_ylabel('Numero de secuencias')
    ax.set_title('Distribucion de longitudes')
    ax.legend()

    plt.tight_layout()
    ruta = os.path.join(carpeta_salida, f"{prefijo}_composicion.png")
    plt.savefig(ruta, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  Grafico guardado: {ruta}")


if __name__ == "__main__":
    _dir = os.path.dirname(os.path.abspath(__file__))
    carpeta_reportes = os.path.join(_dir, "REPORTES", "composicion")

    print("=" * 60)
    print("ANALISIS DE COMPOSICION DE SECUENCIAS")
    print("=" * 60)

    # 1. Analizar la secuencia original de GenBank
    fasta_original = os.path.join(_dir, "DATA", "sequence.fasta")
    if os.path.exists(fasta_original):
        analizar_archivo_fasta(fasta_original, carpeta_reportes)

    # 2. Analizar las secuencias limpias del pipeline
    fasta_limpio_r1 = os.path.join(_dir, "RESULTADOS", "04_fasta_final", "SRR13558497_1_limpio.fasta")
    if os.path.exists(fasta_limpio_r1):
        analizar_archivo_fasta(fasta_limpio_r1, carpeta_reportes)
