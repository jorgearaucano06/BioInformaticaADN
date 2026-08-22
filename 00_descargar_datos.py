"""
00 - Descarga de datos FASTQ reales desde ENA (European Nucleotide Archive)
=============================================================================
Este script descarga datos crudos de secuenciacion del repositorio publico ENA.

Dataset: SRR13558497
  - Secuenciacion de amplicones 18S rRNA (Illumina, paired-end)
  - Organismo: metagenoma de microeucariotas (incluye Myxozoa)
  - 9,614 lecturas (reads), ~5.7 MB de bases
  - Tamano de descarga: ~4 MB total (comprimido con gzip)

Que es paired-end?
  El secuenciador Illumina lee cada fragmento de ADN desde AMBOS extremos:
  - Archivo _1.fastq.gz = lecturas Forward (de izquierda a derecha)
  - Archivo _2.fastq.gz = lecturas Reverse (de derecha a izquierda)
  Esto da mas precision al ensamblar las secuencias.
"""

import os
import urllib.request
import sys

# URLs de descarga desde ENA (European Nucleotide Archive)
ARCHIVOS = {
    "SRR13558497_1.fastq.gz": {
        "url": "https://ftp.sra.ebi.ac.uk/vol1/fastq/SRR135/097/SRR13558497/SRR13558497_1.fastq.gz",
        "descripcion": "Lecturas Forward (Read 1)",
        "bytes_esperados": 1782551,
    },
    "SRR13558497_2.fastq.gz": {
        "url": "https://ftp.sra.ebi.ac.uk/vol1/fastq/SRR135/097/SRR13558497/SRR13558497_2.fastq.gz",
        "descripcion": "Lecturas Reverse (Read 2)",
        "bytes_esperados": 2409071,
    },
}

CARPETA_DESTINO = os.path.join(os.path.dirname(__file__), "DATA")


def mostrar_progreso(bloque, tamano_bloque, tamano_total):
    """Muestra barra de progreso durante la descarga."""
    descargado = bloque * tamano_bloque
    if tamano_total > 0:
        porcentaje = min(100, descargado * 100 / tamano_total)
        barra = "#" * int(porcentaje // 2)
        espacios = " " * (50 - len(barra))
        sys.stdout.write(f"\r  [{barra}{espacios}] {porcentaje:5.1f}% ({descargado/1024:.0f} KB)")
        sys.stdout.flush()


def descargar():
    os.makedirs(CARPETA_DESTINO, exist_ok=True)

    print("=" * 60)
    print("DESCARGA DE DATOS FASTQ DESDE ENA")
    print("=" * 60)
    print(f"Dataset: SRR13558497 (18S rRNA amplicon sequencing)")
    print(f"Destino: {CARPETA_DESTINO}")
    print()

    for nombre, info in ARCHIVOS.items():
        ruta_destino = os.path.join(CARPETA_DESTINO, nombre)

        # Si ya existe y tiene el tamano correcto, no descargar de nuevo
        if os.path.exists(ruta_destino):
            tamano_actual = os.path.getsize(ruta_destino)
            if tamano_actual == info["bytes_esperados"]:
                print(f"[OK] {nombre} ya existe ({tamano_actual/1024:.0f} KB) - saltando")
                continue

        print(f"Descargando: {nombre}")
        print(f"  {info['descripcion']}")
        print(f"  URL: {info['url']}")

        try:
            urllib.request.urlretrieve(info["url"], ruta_destino, reporthook=mostrar_progreso)
            tamano = os.path.getsize(ruta_destino)
            print(f"\n  [OK] Descargado: {tamano/1024:.0f} KB")
        except Exception as e:
            print(f"\n  [ERROR] No se pudo descargar: {e}")
            print(f"  Intenta descargar manualmente desde:")
            print(f"  https://www.ebi.ac.uk/ena/browser/view/SRR13558497")
            return False

        print()

    print("-" * 60)
    print("Descarga completada. Archivos en:", CARPETA_DESTINO)
    print()

    # Mostrar contenido de la carpeta DATA
    print("Contenido de DATA/:")
    for f in sorted(os.listdir(CARPETA_DESTINO)):
        tamano = os.path.getsize(os.path.join(CARPETA_DESTINO, f))
        print(f"  {f:40s} {tamano/1024:8.0f} KB")

    return True


if __name__ == "__main__":
    descargar()
