from Bio import SeqIO

archivo = "data/sequence.fasta"

for registro in SeqIO.parse(archivo, "fasta"):
    print("ID:", registro.id)
    print("Descripción:", registro.description)
    print("Longitud:", len(registro.seq))
    print("Secuencia:", registro.seq[:100])
    print("-" * 50)