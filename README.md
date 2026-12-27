# ProgettoAML

Pose-agnostic anomaly detection con Gaussian Splatting: SplatPose + difetti sintetici (AML 2026).

Paper di riferimento: *SplatPose & Detect* (Kruse et al., CVPRW 2024). TA: Silvio Chito. Dataset: MAD (PAD benchmark).

**Domanda centrale:** i difetti sintetici ottenuti editando i Gaussiani di una splat sono abbastanza realistici da far funzionare un confronto *appreso* meglio del confronto *fisso* di SplatPose sui difetti reali del test set MAD?

**Vincolo che non si viola mai:** il test set MAD serve solo a misurare le prestazioni finali. Nessuna immagine di test, maschera o difetto reale entra nel training, nella scelta degli iperparametri o nella generazione dei sintetici.

Piano di lavoro completo (ruoli, timeline, contratto dati, dipendenze, piani B): **[docs/divisione_lavoro.md](docs/divisione_lavoro.md)**.

Per iniziare a lavorare con il tuo assistente AI (Claude o Gemini): incolla il prompt in **[docs/prompt_onboarding.md](docs/prompt_onboarding.md)** come primo messaggio, poi digli chi sei tra Andrea, Angelo, Francesco e Germana. Se usi Claude Code dentro una copia clonata del repo, il file `CLAUDE.md` alla radice gli dà già lo stesso contesto in automatico.

## I quattro blocchi del progetto

1. **Parte 1** (Andrea): riproduzione di SplatPose su 4 classi MAD-Sim + ablation su 3 iperparametri.
2. **Parte 2** (Angelo): editing della splat (stain, missing, burr) e generazione del dataset sintetico in formato MAD, con maschere esatte.
3. **Parte 3** (Francesco): detector leggero single-stream vs two-stream, addestrato solo su sintetico, testato sui difetti reali.
4. **Metriche + Estensioni + report** (Germana, con supporto incrociato su Estensione 1): modulo metriche comune, Estensione 1 (splat senza pose note), regia del report. Estensione 2 (DINOv2) è condivisa tra Andrea e Francesco.

## Struttura della repository

```
.
├── README.md
├── docs/
│   └── divisione_lavoro.md       # piano completo: ruoli, timeline, contratto dati, piani B
├── notebooks/
│   ├── 00_setup_colab.ipynb      # mount Drive, clone, installa dipendenze, compila il rasterizer
│   └── README.md                 # elenco dei notebook per parte/estensione, uno per owner
├── src/
│   ├── metrics.py                # Image/Pixel AUROC + AUPRO — owner: Germana, usato da tutti
│   ├── splatpose/                # Parte 1 — owner: Andrea
│   ├── editing/                  # Parte 2 — owner: Angelo
│   └── detector/                 # Parte 3 — owner: Francesco
├── results/
│   └── metrics.csv               # un risultato per riga: classe, parte, config, metriche, autore
└── requirements.txt
```

## Dati e checkpoint pesanti (non in git)

Tutto ciò che è binario e pesante — dataset MAD, splat addestrate, pose stimate, render, mappe di anomalia, checkpoint del detector — vive sulla **cartella Drive condivisa** `AML_project/`, mai nel repository:

```
AML_project/
  data/MAD-Sim/<classe>/...
  splats/<classe>/<config>/point_cloud.ply
  poses/<classe>/<config>/test_poses.pt
  renders/<classe>/<config>/        # riferimenti defect-free alla posa stimata
  anomaly_maps/<classe>/<config>/
  synthetic/<classe>/<edit_id>/{image,clean,ref,mask}/   # ref a posa perturbata
  checkpoints/detector/<variante>/
```

## Contratto dati (sintesi — dettagli in docs/divisione_lavoro.md)

| Artefatto | Produttore | Consumatori | Percorso | Formato |
|---|---|---|---|---|
| Splat defect-free | Andrea | Angelo, Francesco | `splats/<classe>/default/point_cloud.ply` | .ply standard 3DGS |
| Pose di test stimate | Andrea | Francesco, Germana | `poses/<classe>/default/test_poses.pt` | dict `{id_img: matrice 4×4 c2w}` |
| Riferimenti renderizzati al test | Andrea | Francesco | `renders/<classe>/default/<id_img>.png` | PNG, stessa risoluzione del test |
| Mappe SplatPose | Andrea | Francesco, Germana | `anomaly_maps/<classe>/default/<id_img>.npy` | float32 H×W + `scores.csv` (colonne `id_img,score`) |
| Dataset sintetico | Angelo | Francesco | `synthetic/<classe>/<edit_id>/{image,clean,ref,mask}/<vista>.png` + `meta.json` | PNG; maschera binaria 0/255; `ref` a posa perturbata; `meta.json` con `"type"` e `"ref_perturbation"` |
| Modulo metriche | Germana | tutti | `src/metrics.py` | `evaluate(maps, scores, gt_masks, labels) -> dict` |
| Checkpoint detector | Francesco | report | `checkpoints/detector/<classe>_<config>/` | pesi + `config.json` |
| Risultati | tutti | Germana (report) | `results/metrics.csv` | una riga per esperimento |

`<id_img>` = `<tipo>_<nome>` dell'immagine di test (es. `Burrs_0`), perché MAD-Sim ripete i nomi dei file tra le cartelle. Classi, tipi di difetto, `meta.json`, cosa contengono `image`/`clean`/`ref`/`mask` (con la perturbazione di posa del `ref`), colonne di `metrics.csv` e nomi dei checkpoint: vedi **Convenzioni sui nomi** in [docs/divisione_lavoro.md](docs/divisione_lavoro.md).

## Setup rapido

1. Apri `notebooks/00_setup_colab.ipynb` su Google Colab.
2. Esegui le celle: monta Drive, clona questo repo, installa le dipendenze, compila il rasterizer CUDA di 3DGS.
3. Segui `docs/divisione_lavoro.md` per i compiti della tua parte e il formato dei file da produrre/consumare.

## Regole di collaborazione

- **Un branch per persona**: `andrea/part1`, `angelo/part2`, `francesco/part3`, `germana/ext1`; merge su `main` dopo revisione veloce di un altro membro.
- **Il test set MAD non si tocca** fuori dagli script di valutazione finale; le scelte di iperparametri si fanno sullo split sintetico di validazione.
- **Ogni risultato in `results/metrics.csv`**, con config e autore — niente numeri solo in chat.
- **Stile figure unico** (colormap, ordine dei pannelli) definito da Germana entro il 27 dicembre.
- **Consegna 15 gennaio 2027. Checkpoint di taglio il 6 gennaio**: se Tabella 1 e Tabella 2 non sono congelate, si rinuncia all'Estensione 2 e agli altri opzionali (variante di realismo, fusione). Dataset sintetico fisso a 2k campioni/classe. Dettagli in `docs/divisione_lavoro.md`.
