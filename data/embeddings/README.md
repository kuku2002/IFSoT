# GO text embedding files

Download the required file from [Zenodo (DOI: 10.5281/zenodo.25402546)](https://doi.org/10.5281/zenodo.25402546) and place it in this directory. Use the **2025-10-10** file for the main analysis and the **2024-11-03** file for the time-split evaluation.

| File | GO release | Use | Bytes |
|---|---|---|---|
| `go_term_embeddings_GO-2025-10-10_3072d.pickle` | 2025-10-10 | Main experiment | 1,186,874,910 |
| `go_term_embeddings_GO-2024-11-03_3072d.pickle` | 2024-11-03 | Temporal evaluation | 489,124,012 |

Both dictionaries contain frozen 3,072-dimensional `text-embedding-3-large`
vectors keyed by GO term ID. Keep their original pickle format. Filename
dates refer to the GO release, not to the embedding model release or upload
date. SHA-256 checksums are recorded in `../manifest.json`.

The loader uses the prepared GO release to choose the corresponding file.
The main experiment uses the 2025-10-10 file; the historical file belongs
with the historical ontology, annotations, universe and labels.

The main file covers all 48,196 GO IDs in the 2025-10-10 ontology (39,354 current and 8,842 obsolete terms); the loader selects only the entries in the prepared vocabulary. The temporal file contains the 17,674 terms represented in the annotations of the historical 12,589-gene prediction universe, rather than the complete 2024-11-03 ontology. Neither file contains `<PAD>` or `<UNK>`; the loader initializes these rows to zero.
