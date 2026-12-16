# Jellyfish literature and source data (organ 31 — Virtual Turritopsis Jellyfish)

Local archive of the external material used to build the first-principles model in
`31_virtual_jellyfish_reversal/jellyfish_model.py`.

## Primary source

Grigorenko AP, Gusev FE, Erofeeva TV, Nikishina VA, Sun L, Leone A, Laktiushkin VS,
Uralsky LI, Andreeva TV, …, Piraino S, Kosevich IA, Rogaev EI.
**Genome reprogramming drives life cycle reversal and organismal rejuvenation.**
*Cell* 189, 7994–8015 (10 December 2026). DOI: 10.1016/j.cell.2026.10.048.
PMID 43166466. OpenAlex: bronze open access.

Data availability statement in the paper:

- NCBI BioProject **PRJNA809122** (sequencing reads; ~4 TB, not downloaded here — ENA
  `filereport` returned no public runs at the time of archiving)
- GenBank **JALIIH000000000** (draft genome assembly), **ON417653** (mitogenome),
  **OR539196/OR539197** (satellite repeats)
- Mendeley Data **10.17632/vj2gp7zpxk.1** (the "Key resources" table's DOI
  10.17632/3x9t5pjyzz.1 resolves to 404)

## What is in `cell_2026/`

| File | Source | Content |
|------|--------|---------|
| `paper_grigorenko_2026_cell.pdf` | publisher PDF (user download) | main article |
| `mmc1_supplemental_information.pdf` | Elsevier CDN `1-s2.0-S0092867426013413-mmc1.pdf` | Supplemental information (Table S1–S6, Figure S1–S13) |
| `mmc2_ish_cloning_protocol.pdf` | Elsevier CDN `…-mmc2.pdf` | in-situ hybridisation / cloning protocol |
| `mmc3_sample_metadata.xlsx` | Elsevier CDN `…-mmc3.xlsx` | per-sample metadata (999 rows: species, assay, deposit, stage, compound, platform, reads) |
| `mmc4_primers.xlsx` | Elsevier CDN `…-mmc4.xlsx` | primers |
| `mmc5_data_s1_morphology.pdf` | Elsevier CDN `…-mmc5.pdf` | Data S1: morphology, histology, ultrastructure |
| `mmc6_data_s2_genomic_analyses.pdf` | Elsevier CDN `…-mmc6.pdf` | Data S2: phylogenomic and genomic analyses (Tables DS2.1–DS2.17) |
| `mendeley_supporting_information.pdf` | Mendeley Data vj2gp7zpxk | Supporting information: genome analysis, RNA-seq / ATAC-seq, WGCNA modules, snRNA-seq methods, trajectories, PRR inhibitor and chemical-induction results |
| `mendeley_file_manifest.json` | Mendeley Data API `files` endpoint | recursive manifest of all 53 dataset files (xlsx tables `Table_DS2.*`, `Table_M*`, videos, `Tdohrnii.genes.gtf`, `Data_M1.additional_models.gff3`) |
| `extracted_text/*.txt` | `pdftotext -layout` of the PDFs above | searchable plain text used when reading the paper |

SHA-256 checksums (for re-verification against the publisher / Mendeley copies):

```
9085981e08e4544a48101862d05951a0fb8721cfa71104ff5ff646534d2fe711  paper_grigorenko_2026_cell.pdf
5a0b3a011b43bb955caa7ce3a840b05307964a4396ac7b107c238857e089e9a5  mmc1_supplemental_information.pdf
8315043ad35e0532b1ed06fe0a7e00279b63445b59ebde4c5099aa9d361f0dae  mmc2_ish_cloning_protocol.pdf
c0228bb0752b8fbcb9d35ca42ebb933b2248fb6e87ed998351606ea6b03ceb31  mmc3_sample_metadata.xlsx
de3d4aa91deb3ce46b1ec08bbb32120d2f2a70ed0bd4b49bb0949a523f36bd9e  mmc4_primers.xlsx
98a5e7cd33c879ec4ed7da6351ecfa82bac57b33dfa979b2bb85667f92cb3e1e  mmc5_data_s1_morphology.pdf
d5e16443b52ad35a3272af87563c90a25bf22b046dcf93c012febc442f7445d4  mmc6_data_s2_genomic_analyses.pdf
96c3b8b71f60e1be0fac578637c6e5665101290674e90818ed062dede3d43b9e  mendeley_supporting_information.pdf
```

## What the model used, and what is not archived

- Used (read, not executed): gene identities and orthologs (tdoh9_g14403 NFIC,
  tdoh9_g8568 Wnt11, tdoh9_g30810 RAS, tdoh9_g22750 FoxO, K7→K1a trajectory genes), the
  chemical-genetics matrix (ADT-007, BAY-293, LY294002, ipatasertib, SAHA, TSA, CUDC-907,
  PD98059, SB203580, SP600125), the washout rule (15–28 h, otherwise arrest at cyst) and the
  stage timing. These set the signs, the structure of the 12 axes and the scenario checks
  in `31_virtual_jellyfish_reversal/` — the rate constants themselves are illustrative.
- Not archived: the raw sequencing reads (PRJNA809122, ~4 TB) and the Mendeley Excel
  tables (e.g. `Table_DS2.9.xlsx`, `Table_M56.xlsx`). They are listed in
  `mendeley_file_manifest.json` with their Mendeley file ids; Mendeley Data serves them
  behind Cloudflare, so a direct `curl` gets 403 — fetch them through a browser session
  opened on <https://data.mendeley.com/datasets/vj2gp7zpxk/1> if quantitative fold-changes
  or time courses are needed for a later calibration pass.
- The model prototype scripts and RSI logs used during construction stayed in the
  session scratch area (`/tmp/jelly_proto/`) and are not part of the repository.
