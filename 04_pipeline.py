"""
04 - Pipeline Completo de Procesamiento de Secuencias
======================================================
Este script ejecuta el pipeline completo:
  FASTQ crudo -> QC inicial -> Limpieza -> QC post-limpieza -> FASTA limpio

Es el script principal que un laboratorio ejecutaria para procesar
sus datos de secuenciacion de forma automatica.

Uso:
  python 04_pipeline.py                          # usa archivos por defecto
  python 04_pipeline.py datos_1.fastq.gz datos_2.fastq.gz  # archivos custom
"""

import os
import sys
import time
import json
import numpy as np

# Importar nuestros modulos
from importlib.machinery import SourceFileLoader

# Cargar modulos desde archivos del proyecto
_dir = os.path.dirname(os.path.abspath(__file__))
mod_qc = SourceFileLoader('qc', os.path.join(_dir, '02_control_calidad.py')).load_module()
mod_limpieza = SourceFileLoader('limpieza', os.path.join(_dir, '03_limpieza.py')).load_module()


def ejecutar_pipeline(archivos_fastq, carpeta_salida="RESULTADOS"):
    """
    Ejecuta el pipeline completo de procesamiento.

    Args:
        archivos_fastq: lista de rutas a archivos FASTQ
        carpeta_salida: carpeta donde guardar todos los resultados
    """
    inicio_total = time.time()

    # Crear estructura de carpetas
    carpeta_qc_antes = os.path.join(carpeta_salida, "01_QC_antes")
    carpeta_limpio = os.path.join(carpeta_salida, "02_limpio")
    carpeta_qc_despues = os.path.join(carpeta_salida, "03_QC_despues")
    carpeta_fasta = os.path.join(carpeta_salida, "04_fasta_final")

    for carpeta in [carpeta_qc_antes, carpeta_limpio, carpeta_qc_despues, carpeta_fasta]:
        os.makedirs(carpeta, exist_ok=True)

    print("=" * 70)
    print("  PIPELINE DE PROCESAMIENTO DE SECUENCIAS DE ADN")
    print("  BioInformaticaADN v1.0")
    print("=" * 70)
    print()
    print(f"  Archivos de entrada: {len(archivos_fastq)}")
    for f in archivos_fastq:
        tamano = os.path.getsize(f) / 1024 / 1024
        print(f"    - {os.path.basename(f)} ({tamano:.1f} MB)")
    print(f"  Carpeta de salida:   {carpeta_salida}/")
    print()

    # ========================================================
    # PASO 1: Control de calidad ANTES de limpiar
    # ========================================================
    print("=" * 70)
    print("  PASO 1/4: Control de Calidad (datos crudos)")
    print("=" * 70)

    qc_antes = []
    for archivo in archivos_fastq:
        stats = mod_qc.generar_reporte_calidad(archivo, carpeta_qc_antes)
        qc_antes.append(stats)

    # ========================================================
    # PASO 2: Limpieza (trimming + filtrado)
    # ========================================================
    print("\n" + "=" * 70)
    print("  PASO 2/4: Limpieza de lecturas")
    print("=" * 70)

    limpieza_stats = []
    archivos_limpios = []
    for archivo in archivos_fastq:
        nombre = os.path.basename(archivo)
        nombre_limpio = nombre.replace('.fastq', '_limpio.fastq')
        ruta_salida_limpio = os.path.join(carpeta_limpio, nombre_limpio)

        stats = mod_limpieza.limpiar_archivo_fastq(archivo, ruta_salida_limpio)
        limpieza_stats.append(stats)
        archivos_limpios.append(ruta_salida_limpio)

    # ========================================================
    # PASO 3: Control de calidad DESPUES de limpiar
    # ========================================================
    print("\n" + "=" * 70)
    print("  PASO 3/4: Control de Calidad (datos limpios)")
    print("=" * 70)

    qc_despues = []
    for archivo in archivos_limpios:
        stats = mod_qc.generar_reporte_calidad(archivo, carpeta_qc_despues)
        qc_despues.append(stats)

    # ========================================================
    # PASO 4: Conversion a FASTA
    # ========================================================
    print("\n" + "=" * 70)
    print("  PASO 4/4: Conversion a FASTA")
    print("=" * 70)

    for archivo in archivos_limpios:
        nombre_fasta = os.path.basename(archivo).replace('.fastq.gz', '.fasta').replace('.fastq', '.fasta')
        ruta_fasta = os.path.join(carpeta_fasta, nombre_fasta)
        mod_limpieza.convertir_a_fasta(archivo, ruta_fasta)

    # ========================================================
    # REPORTE FINAL
    # ========================================================
    duracion = time.time() - inicio_total

    print("\n" + "=" * 70)
    print("  REPORTE FINAL DEL PIPELINE")
    print("=" * 70)

    for i, archivo in enumerate(archivos_fastq):
        nombre = os.path.basename(archivo)
        print(f"\n  {nombre}:")
        print(f"  {'Metrica':<30} {'Antes':>12} {'Despues':>12} {'Cambio':>12}")
        print(f"  {'-'*66}")

        metricas = [
            ("Total lecturas", "total_lecturas", "d"),
            ("Calidad promedio (Phred)", "calidad_promedio", ".1f"),
            ("Contenido GC (%)", "contenido_gc", ".1f"),
            ("Lecturas >= Q30 (%)", "lecturas_q30_pct", ".1f"),
        ]

        for etiqueta, campo, fmt in metricas:
            antes = qc_antes[i][campo]
            despues = qc_despues[i][campo]
            if isinstance(antes, int):
                cambio = despues - antes
                signo = "+" if cambio >= 0 else ""
                print(f"  {etiqueta:<30} {antes:>12,} {despues:>12,} {signo}{cambio:>11,}")
            else:
                cambio = despues - antes
                signo = "+" if cambio >= 0 else ""
                print(f"  {etiqueta:<30} {antes:>12{fmt}} {despues:>12{fmt}} {signo}{cambio:>11{fmt}}")

    print(f"\n  Duracion total: {duracion:.1f} segundos")
    print(f"\n  Archivos generados:")
    print(f"    Reportes QC (antes):  {carpeta_qc_antes}/")
    print(f"    Datos limpios:        {carpeta_limpio}/")
    print(f"    Reportes QC (despues):{carpeta_qc_despues}/")
    print(f"    FASTA finales:        {carpeta_fasta}/")

    # Guardar reporte en JSON
    reporte = {
        "fecha": time.strftime("%Y-%m-%d %H:%M:%S"),
        "archivos": [os.path.basename(f) for f in archivos_fastq],
        "duracion_segundos": round(duracion, 1),
        "qc_antes": [{k: v for k, v in s.items() if k != "calidad_por_posicion"} for s in qc_antes],
        "limpieza": limpieza_stats,
        "qc_despues": [{k: v for k, v in s.items() if k != "calidad_por_posicion"} for s in qc_despues],
    }
    ruta_json = os.path.join(carpeta_salida, "reporte_pipeline.json")
    with open(ruta_json, 'w', encoding='utf-8') as f:
        json.dump(reporte, f, indent=2, ensure_ascii=False)
    print(f"    Reporte JSON:         {ruta_json}")

    print("\n" + "=" * 70)
    print("  PIPELINE COMPLETADO")
    print("=" * 70)

    return reporte


if __name__ == "__main__":
    carpeta_data = os.path.join(_dir, "DATA")

    # Usar archivos de linea de comandos o los por defecto
    if len(sys.argv) > 1:
        archivos = sys.argv[1:]
    else:
        archivos = [
            os.path.join(carpeta_data, "SRR13558497_1.fastq.gz"),
            os.path.join(carpeta_data, "SRR13558497_2.fastq.gz"),
        ]

    # Verificar que existen
    for f in archivos:
        if not os.path.exists(f):
            print(f"[ERROR] No se encontro: {f}")
            print("Ejecuta primero: python 00_descargar_datos.py")
            sys.exit(1)

    ejecutar_pipeline(archivos)
