# Pipeline de Bioinformatica - Analisis de ADN 18S rRNA

Pipeline completo para procesar datos de secuenciacion de ADN, desde las lecturas crudas hasta la identificacion de especies por Machine Learning. Trabaja con secuencias 18S rRNA de peces de agua dulce.

El proyecto arranca con datos reales de Illumina (paired-end) descargados de ENA, los procesa paso a paso, y al final puede identificar el genero de un organismo sin necesidad de conexion a internet ni BLAST.

## Por que este proyecto

Queria entender como funciona un pipeline de bioinformatica real, no solo la teoria. Cada script implementa desde cero (sin wrappers) lo que normalmente harian herramientas como FastQC, Trimmomatic o BLAST, para entender que pasa por dentro. El clasificador ML al final es la parte de ciencia de datos: toma secuencias de ADN y las convierte en vectores numericos para que un modelo pueda aprender patrones.

## Pipeline

```
Datos crudos FASTQ
       |
       v
[00] Descarga desde ENA (SRR13558497, Illumina paired-end)
       |
       v
[01] Exploracion inicial del FASTA
       |
       v
[02] Control de calidad (tipo FastQC, pero hecho a mano)
       |
       v
[03] Limpieza / trimming (tipo Trimmomatic)
       |
       v
[04] Pipeline automatizado (encadena 00-03)
       |
       v
[05] Analisis de composicion (GC content, dinucleotidos, Chargaff)
       |
       v
[06] BLAST contra GenBank --> identifica Labeo rohita
       |
       v
[07] Arbol filogenetico (Neighbor-Joining + bootstrap 10,000 replicas)
       |
       v
[08] Merge de lecturas paired-end
       |
       v
[09] Ensamblaje de novo --> secuencia consenso de 1,798 bp
       |
       v
[10] Clasificador ML --> identifica genero sin internet
```

## Resultados

### BLAST

La secuencia consenso ensamblada dio 100% de identidad con *Labeo rohita* en GenBank (E-value: 4.0e-150). Tambien salio muy cercana a *Cirrhinus*, lo cual tiene sentido porque ambos son ciprinidos.

### Arbol filogenetico

Se construyo con Neighbor-Joining y 10,000 replicas de bootstrap. Los salmonidos (Salmo, Oncorhynchus) se agrupan juntos, los ciprinidos por otro lado, etc. El arbol confirma las relaciones taxonomicas conocidas.

![Arbol filogenetico](REPORTES/filogenetica/arbol_filogenetico.png)

### Clasificador ML

Entrene dos modelos (Random Forest y SVM) con 90 secuencias 18S rRNA de 8 generos de peces descargadas de GenBank. El Random Forest quedo con 96.7% de accuracy en validacion cruzada.

Cada secuencia se convierte en un vector de 338 features:
- Frecuencias de k-mers (k=3: 64 features, k=4: 256 features)
- Contenido GC
- Longitud normalizada
- Frecuencias de dinucleotidos (16 features)

La prueba final: le di la secuencia de *Labeo rohita* que ensamble en el paso 09, y la clasifico correctamente con 96% de confianza.

![Matriz de confusion](REPORTES/clasificador_ml/matriz_confusion.png)

![Features mas importantes](REPORTES/clasificador_ml/importancia_features.png)

![PCA del espacio de secuencias](REPORTES/clasificador_ml/espacio_secuencias_pca.png)

El modelo tiene umbrales de confianza: si la probabilidad es menor a 60% responde "DESCONOCIDO", y si hay dos generos muy cercanos responde "AMBIGUO". Prefiero que diga "no se" a que adivine mal.

## Estructura del proyecto

```
BioInformaticaADN/
|
|-- DATA/
|   |-- SRR13558497_1.fastq.gz        # Lecturas forward (R1)
|   |-- SRR13558497_2.fastq.gz        # Lecturas reverse (R2)
|   |-- sequence.fasta                 # Secuencia de referencia
|   +-- entrenamiento_ml/             # Datos de entrenamiento del clasificador
|
|-- RESULTADOS/
|   |-- 01_QC_antes/                   # Reportes de calidad pre-limpieza
|   |-- 02_limpio/                     # Lecturas limpias
|   |-- 03_QC_despues/                 # Reportes de calidad post-limpieza
|   |-- 04_fasta_final/               # FASTAs convertidos
|   |-- 05_consenso/                   # Secuencia consenso ensamblada
|   +-- clasificador_ml/              # Modelo ML guardado (.joblib)
|
|-- REPORTES/
|   |-- composicion/                   # Graficos de composicion nucleotidica
|   |-- filogenetica/                  # Arbol + matriz de distancias
|   |-- clasificador_ml/              # Graficos y reporte del clasificador
|   |-- blast_resultados.txt          # Resultado de BLAST
|   +-- blast_hits.json               # Hits en formato JSON
|
|-- 00_descargar_datos.py              # Descarga FASTQ desde ENA
|-- 01_exploracion.py                  # Exploracion basica de FASTA
|-- 02_control_calidad.py              # QC tipo FastQC
|-- 03_limpieza.py                     # Trimming tipo Trimmomatic
|-- 04_pipeline.py                     # Orquestador del pipeline
|-- 05_analisis_composicion.py         # GC content, dinucleotidos
|-- 06_blast.py                        # Busqueda BLAST en GenBank
|-- 07_filogenetica.py                 # Arbol filogenetico con bootstrap
|-- 08_merge_pares.py                  # Merge de paired-end reads
|-- 09_ensamblaje.py                   # Ensamblaje de novo
+-- 10_clasificador_ml.py             # Clasificador ML de especies
```

## Como usarlo

### Requisitos

- Python 3.10+
- Conexion a internet (para descargar datos de ENA y GenBank)

### Instalacion

```bash
pip install biopython numpy scipy matplotlib scikit-learn pandas
```

### Ejecutar el pipeline completo

```bash
# Descargar datos crudos
python 00_descargar_datos.py

# Pipeline de procesamiento (QC + limpieza + conversion)
python 04_pipeline.py

# Analisis
python 05_analisis_composicion.py
python 06_blast.py
python 07_filogenetica.py

# Merge y ensamblaje
python 08_merge_pares.py
python 09_ensamblaje.py

# Clasificador ML (entrena desde cero)
python 10_clasificador_ml.py
```

### Clasificar una secuencia nueva

Una vez entrenado el modelo, se puede clasificar cualquier FASTA sin internet:

```bash
python 10_clasificador_ml.py mi_secuencia.fasta
```

## Tecnologias

- **BioPython** - parseo de FASTA/FASTQ, Entrez para descargas de GenBank, BLAST remoto
- **NumPy / SciPy** - calculos vectorizados, matrices de distancia, estadistica
- **scikit-learn** - Random Forest, SVM, validacion cruzada, PCA
- **Matplotlib** - todos los graficos y visualizaciones

## Datos

- **Dataset**: SRR13558497 (ENA/NCBI SRA)
- **Tipo**: Illumina paired-end, amplicones 18S rRNA
- **Organismo principal**: *Labeo rohita* (carpa india)
- **Lecturas**: 9,614 reads paired-end
- **Secuencia consenso final**: 1,798 bp
