"""
06 - BLAST: Identificacion de organismos por similitud de secuencia
====================================================================
BLAST (Basic Local Alignment Search Tool) compara tu secuencia contra
todas las secuencias conocidas en GenBank para encontrar las mas similares.

Es como buscar en Google pero para ADN:
  - Tu das una secuencia desconocida
  - BLAST te dice a que organismo se parece mas
  - Te da un "score" de que tan similar es

Usamos BLAST online del NCBI via Biopython (no necesitamos instalar nada).

IMPORTANTE: BLAST online puede tardar 1-5 minutos dependiendo del
trafico del servidor del NCBI. Es un servicio gratuito y publico.
"""

import os
import sys
import time
from Bio import SeqIO
from Bio.Blast import NCBIWWW, NCBIXML


def buscar_blast(secuencia, descripcion="secuencia", programa="blastn",
                 base_datos="nt", max_resultados=10):
    """
    Envia una secuencia a BLAST online del NCBI.

    Args:
        secuencia: string con la secuencia de ADN
        descripcion: nombre para identificar la busqueda
        programa: blastn (ADN vs ADN), blastp (proteina vs proteina), etc.
        base_datos: nt (nucleotidos), nr (no redundante), etc.
        max_resultados: cuantos hits retornar

    Returns:
        lista de diccionarios con los resultados
    """
    print(f"\n  Enviando a BLAST online...")
    print(f"    Programa: {programa}")
    print(f"    Base de datos: {base_datos}")
    print(f"    Longitud secuencia: {len(secuencia)} bp")
    print(f"    Esperando respuesta del NCBI (puede tardar unos minutos)...")

    inicio = time.time()

    # Enviar a BLAST (esto conecta al servidor del NCBI)
    resultado_handle = NCBIWWW.qblast(
        programa,
        base_datos,
        secuencia,
        hitlist_size=max_resultados,
        expect=0.001,  # E-value threshold
    )

    duracion = time.time() - inicio
    print(f"    Respuesta recibida en {duracion:.0f} segundos")

    # Parsear resultados XML
    blast_record = NCBIXML.read(resultado_handle)

    resultados = []
    for alignment in blast_record.alignments:
        for hsp in alignment.hsps:
            identidad = hsp.identities / hsp.align_length * 100
            cobertura = hsp.align_length / len(secuencia) * 100

            resultados.append({
                "titulo": alignment.title,
                "accession": alignment.accession,
                "longitud_hit": alignment.length,
                "score": hsp.score,
                "e_value": hsp.expect,
                "identidad_pct": identidad,
                "cobertura_pct": cobertura,
                "gaps": hsp.gaps,
                "alineamiento_longitud": hsp.align_length,
                "query_inicio": hsp.query_start,
                "query_fin": hsp.query_end,
                # Guardar fragmento del alineamiento
                "query_aln": hsp.query[:80],
                "match_aln": hsp.match[:80],
                "sbjct_aln": hsp.sbjct[:80],
            })

    return resultados


def mostrar_resultados_blast(resultados, titulo=""):
    """Muestra los resultados de BLAST de forma legible."""
    if titulo:
        print(f"\n{'=' * 70}")
        print(f"  RESULTADOS BLAST: {titulo}")
        print(f"{'=' * 70}")

    if not resultados:
        print("  No se encontraron resultados similares.")
        return

    print(f"\n  {'#':<3} {'Identidad':>9} {'Cobertura':>9} {'E-value':>12} Organismo")
    print(f"  {'-'*70}")

    for i, r in enumerate(resultados, 1):
        # Extraer nombre del organismo del titulo
        titulo_corto = r['titulo']
        if len(titulo_corto) > 60:
            titulo_corto = titulo_corto[:57] + "..."

        print(f"  {i:<3} {r['identidad_pct']:>8.1f}% {r['cobertura_pct']:>8.1f}% {r['e_value']:>12.1e} {titulo_corto}")

    # Mostrar el mejor hit en detalle
    mejor = resultados[0]
    print(f"\n  MEJOR HIT (mas similar):")
    print(f"  {'-'*60}")
    print(f"    Titulo: {mejor['titulo']}")
    print(f"    Accession: {mejor['accession']}")
    print(f"    Identidad: {mejor['identidad_pct']:.1f}% ({mejor['alineamiento_longitud']} bp alineados)")
    print(f"    Cobertura: {mejor['cobertura_pct']:.1f}%")
    print(f"    E-value: {mejor['e_value']:.1e}")
    print(f"    Score: {mejor['score']}")

    print(f"\n    Fragmento del alineamiento:")
    print(f"    Query:  {mejor['query_aln']}")
    print(f"    Match:  {mejor['match_aln']}")
    print(f"    Sbjct:  {mejor['sbjct_aln']}")

    # Explicar E-value
    print(f"\n  Que significa el E-value?")
    print(f"    E-value = probabilidad de encontrar este match por AZAR")
    print(f"    E < 1e-50: match excelente (casi seguro que es el mismo gen)")
    print(f"    E < 1e-10: match significativo")
    print(f"    E > 0.01:  match dudoso, podria ser coincidencia")


if __name__ == "__main__":
    _dir = os.path.dirname(os.path.abspath(__file__))

    print("=" * 70)
    print("  BLAST - IDENTIFICACION DE ORGANISMOS POR SIMILITUD")
    print("  (Conectando al servidor del NCBI)")
    print("=" * 70)

    # Cargar la secuencia original
    ruta_fasta = os.path.join(_dir, "DATA", "sequence.fasta")
    registro = next(SeqIO.parse(ruta_fasta, "fasta"))

    print(f"\n  Secuencia: {registro.id}")
    print(f"  Descripcion: {registro.description}")
    print(f"  Longitud: {len(registro.seq)} bp")

    # Ejecutar BLAST
    resultados = buscar_blast(
        str(registro.seq),
        descripcion=registro.id,
        max_resultados=10
    )

    mostrar_resultados_blast(resultados, registro.id)

    # Guardar resultados en texto
    carpeta_reportes = os.path.join(_dir, "REPORTES")
    os.makedirs(carpeta_reportes, exist_ok=True)

    ruta_salida = os.path.join(carpeta_reportes, "blast_resultados.txt")
    with open(ruta_salida, 'w', encoding='utf-8') as f:
        f.write(f"BLAST Results for {registro.id}\n")
        f.write(f"{'='*70}\n\n")
        for i, r in enumerate(resultados, 1):
            f.write(f"Hit #{i}\n")
            f.write(f"  Title: {r['titulo']}\n")
            f.write(f"  Accession: {r['accession']}\n")
            f.write(f"  Identity: {r['identidad_pct']:.1f}%\n")
            f.write(f"  Coverage: {r['cobertura_pct']:.1f}%\n")
            f.write(f"  E-value: {r['e_value']:.1e}\n\n")
    print(f"\n  Resultados guardados en: {ruta_salida}")

    # Guardar los accessions de los hits para que 07_filogenetica.py
    # los use automaticamente (descargar "primos" de cualquier especie)
    import json
    datos_blast = {
        "query_id": registro.id,
        "query_descripcion": registro.description,
        "hits": [
            {"accession": r["accession"], "identidad": r["identidad_pct"],
             "titulo": r["titulo"]}
            for r in resultados
        ]
    }
    ruta_json = os.path.join(carpeta_reportes, "blast_hits.json")
    with open(ruta_json, 'w', encoding='utf-8') as f:
        json.dump(datos_blast, f, indent=2, ensure_ascii=False)
    print(f"  Accessions para filogenia: {ruta_json}")
    print(f"\n  Ahora puedes ejecutar: python 07_filogenetica.py")
    print(f"  El arbol se construira automaticamente con los 'primos' encontrados.")
