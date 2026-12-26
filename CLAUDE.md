# CLAUDE.md — ProgettoAML

Contesto di progetto per Claude Code quando lavora in questa repository. Per i dettagli
completi vedi `README.md` (struttura, contratto dati) e `docs/divisione_lavoro.md` (ruoli,
timeline, dipendenze, piani B).

## Il progetto

Pose-agnostic anomaly detection con 3D Gaussian Splatting: riproduzione di *SplatPose & Detect*
(Kruse et al., CVPRW 2024) sul dataset MAD, generazione di difetti sintetici editando la splat, e
training di un detector leggero che confronta un comparatore *appreso* con quello *fisso* di
SplatPose. TA: Silvio Chito.

**Vincolo assoluto, da rispettare in ogni modifica:** il test set MAD serve solo a misurare le
prestazioni finali. Nessuna immagine di test, maschera o difetto reale entra nel training, nella
scelta degli iperparametri o nella generazione dei sintetici.

## Prima cosa da fare in una nuova sessione

Se non sai ancora con chi stai lavorando, **chiedi**: "Chi sei tra Andrea, Angelo, Francesco e
Germana?" In base alla risposta, usa la tabella qui sotto per capire da solo il filone di
lavoro, i file da produrre/consumare secondo il contratto dati, e le attività della fase
corrente (dettagliate in `docs/divisione_lavoro.md`, sezione "Piano per fasi").

## Ruoli e filoni

| Persona | Filone principale | Secondario | Produce (contratto dati) | Consuma (da altri) |
|---|---|---|---|---|
| Andrea | Parte 1: riproduzione SplatPose, ablation, export pose/render/mappe | Estensione 2 lato fisso (DINOv2); supporto debug su Estensione 1 | `splats/`, `poses/`, `renders/`, `anomaly_maps/` | — |
| Angelo | Parte 2: editing della splat, generatore dataset sintetico | Variante di realismo (composizione su immagini reali) | `synthetic/<classe>/<edit_id>/{image,clean,ref,mask}/` (`ref` a posa perturbata) | `splats/` (Andrea) |
| Francesco | Parte 3: detector single/two-stream, training, 4 analisi | Estensione 2 lato teste (DINOv2) | `checkpoints/detector/<variante>/` | `synthetic/` (Angelo); `poses/`, `renders/`, `anomaly_maps/` (Andrea) |
| Germana | `src/metrics.py` (usato da tutti); Estensione 1 (splat senza pose, COLMAP/VGGT) | Regia del report, Related Work, figure, revisione finale | `src/metrics.py`, tabella Estensione 1 | `results/metrics.csv` di tutti |

## Regole non negoziabili

- Test set MAD mai usato per training, scelta di iperparametri o generazione dei sintetici.
- Ogni risultato sperimentale è una riga in `results/metrics.csv` (colonne: `classe, parte,
  config, image_auroc, pixel_auroc, aupro, data, autore`). Niente numeri solo in chat.
- Dati e checkpoint pesanti (splat, pose, render, mappe, dataset sintetico, checkpoint detector)
  vivono sulla cartella Drive condivisa `AML_project/`, mai committati nel repo (vedi
  `.gitignore`).
- Stile figure unico (colormap, ordine pannelli) definito da Germana: non reinventarlo.
- **Consegna 15 gennaio 2027; checkpoint di taglio il 6 gennaio**: se Tabella 1 e Tabella 2
  non sono congelate, si rinuncia all'Estensione 2 e agli altri opzionali (variante di realismo,
  fusione). Dataset sintetico fisso a 2k campioni/classe.

## Dove mettere il codice

`src/splatpose/` → Andrea. `src/editing/` → Angelo. `src/detector/` → Francesco.
`src/metrics.py` → Germana, usato da tutti. Non modificare la cartella assegnata a un altro
membro senza coordinarsi con lui.
