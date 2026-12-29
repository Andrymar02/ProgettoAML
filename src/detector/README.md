# src/detector — Parte 3 (owner: Francesco)

Detector leggero addestrato solo su dati sintetici (Parte 2), testato sui difetti reali di
MAD-Sim usando pose e riferimenti stimati da SplatPose (Parte 1):

- Dataloader per il formato del contratto dati (immagine, riferimento, maschera).
- Dati mock 2D (CutPaste/DRAEM-style) per sviluppare training/valutazione prima che il
  dataset sintetico v1 di Angelo sia pronto.
- Backbone EfficientNet-B4 congelato (stessi layer di SplatPose).
- Testa single-stream ("image only") e testa two-stream ("image + ref."), loss focal + Dice.
- Script di valutazione (Tabella 2) e le quattro analisi obbligatorie: per tipo di difetto,
  tipi non visti, scaling, cross-object 4×4.

Serve anche per l'Estensione 2 lato teste (stesse due teste con feature DINOv2).

## File

| File | Cosa contiene | Step |
|---|---|---|
| `common.py` | Percorsi Drive, classi, costanti prese da SplatPose, etichette `parte` per il CSV, `set_seed`, `RunConfig`, `save_config` | 1 ✓ |
| `mock.py` | Difetti 2D (stain/hole/paste + 25% normali) generati al volo a 224×224 dalle immagini di training (`MockDataset`, `preview`); mai salvati né su Drive né nel repo | 2 ✓ |
| `augment.py` | Disturbo del reference (`jitter_reference`: shift, rotazione, blur, colore) che imita un render a posa stimata, più `object_mask`; `composite`: sposta il difetto renderizzato sulla foto reale di training della stessa vista (foto + (image − clean)) | 3 ✓ |
| `data.py` | `TripletDataset` (sintetici `{image,clean,ref,mask}`, split per `edit_id`, filtri `types`/`max_samples`, normali = `clean` + `ref`, jitter 2D solo sui `ref` non perturbati secondo `meta.json`; con `real_images=True` l'immagine è la foto di **training** di MAD della stessa vista: i normali sono la foto, i difettosi la foto con il difetto sopra, il `ref` resta il render) e `MadTestDataset` (solo valutazione, `ref` se ci sono i render) | 3 ✓ |
| `model.py` | `load_splatpose_backbone` (EfficientNet-B4 di SplatPose, congelato), `Head` (unica testa, cambia solo l'input), `Detector` (single/two-stream) | 4 ✓ |
| `losses.py` | Focal (torchvision, α=0,75) + Dice; `anomaly_maps` (sigmoide + gaussiana σ=4 come SplatPose) e `image_score` (massimo della mappa) | 5 ✓ |
| `train.py` | `train(cfg)`: allena solo la testa (Adam con learning rate cosine fino a 0 all'ultima iterazione, loop a iterazioni, flip orizzontale; `data` = `mock`, `synthetic` o `composite`), valida ogni 250 iterazioni sulla validazione sintetica, salva `config.json`, `best.pt` (media AUROC immagine/pixel), `last.pt` (ripresa dopo disconnessione), `log.csv`, `val_preview.png`; `load_trained(run_dir)`; CLI `python -m src.detector.train` | 6 ✓ |
| `evaluate.py` | `evaluate_checkpoint(run_dir, test_class)` e `evaluate_splatpose(test_class)`: stesse immagini, maschere 224×224 e `evaluate()` di `src/metrics.py` per entrambi, su tutto il test e per tipo; salva le mappe in `<run_dir>/maps_<classe>/`; righe in `metrics.csv` (`parte3_tabella2` / `_tipi` / `_scaling` / `_crossobject`) senza doppioni; CLI `python -m src.detector.evaluate` | 7 ✓ |

Il notebook `notebooks/part3_detector.ipynb` importa questi moduli e lancia gli esperimenti; la
logica sta solo qui.

## Cosa riusiamo da SplatPose (letto in `third_party/SplatPose/train_and_render.py`)

- **Backbone:** EfficientNet-B4 dell'implementazione inclusa nel repo ufficiale (pesi
  `efficientnet-b4-6ed6700e.pth`), `outlayers [1,2,3,4]` → blocchi `[1,5,9,21]`, canali
  `[24,32,56,160]`, stride `[2,4,8,16]`. Non timm: i pesi B4 di timm sono diversi.
- **Input:** resize a 224, normalizzazione ImageNet.
- **Mappa fissa:** MSE per pixel sull'RGB normalizzato + per ogni layer MSE sommata sui canali e
  riportata a 224; smoothing gaussiano `sigma=4`; normalizzazione min-max su tutto il test.
- **Score immagine:** massimo della mappa. Le metriche si calcolano a 224×224 (maschere ridotte
  con nearest).

## Convenzioni (allineate alla Parte 1)

- `third_party/SplatPose/` resta intoccato: il backbone si importa da lì, non si copia né si
  modifica (come in `src/splatpose/`).
- Classi con i codici MAD (`02Unicorn`, `03Mallard`, `07Owl`, `16Cat`), gli stessi di
  `run_class.py --class`.
- Righe di `results/metrics.csv` scritte come `run_class.py`: stesso ordine di colonne, data ISO.
  Colonna `parte`: `parte3_tabella2`, `parte3_tipi`, `parte3_scaling`, `parte3_crossobject`
  (Andrea usa `parte1_riproduzione`). Colonna `config`: la variante, es.
  `two_stream_synthetic_all_full_s0` (`RunConfig.config_label`). Con le foto reali di
  training: `two_stream_composite_all_full_s0` (da aggiungere alle etichette del contratto se
  diventa il metodo principale).
- Commenti e docstring nel codice in inglese, README in italiano.

## Eseguire in locale

Lo stesso codice gira su Colab (GPU) e in locale (CPU): i percorsi partono da `AML_DRIVE_ROOT`
e il device da `common.DEVICE`. In locale si fanno sviluppo e prove rapide (mock, dataloader,
pochi passi di training); i training completi e la valutazione sul test si fanno su Colab.

Setup una tantum (ambiente conda con Python 3.11 come Colab, torch per CPU):

```bash
conda create -n aml python=3.11 -y
conda activate aml
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt efficientnet_pytorch
# cartella dati locale FUORI dal repo, stessa struttura del Drive condiviso
conda env config vars set AML_DRIVE_ROOT=$HOME/Universita/aml/AML_project_local -n aml
```

Dentro `AML_project_local/` si copia solo ciò che serve, con gli stessi sottopercorsi del Drive
(es. `data/MAD-Sim/<classe>/train/good/`). Uso:

```bash
conda activate aml            # imposta AML_DRIVE_ROOT
python -c "from src.detector.mock import MockDataset, preview; \
preview(MockDataset('02Unicorn', n=8, fixed=True), n=8, path='/tmp/mock.png')"
```

## Convenzioni sui nomi

Sono scritte nel contratto dati (`docs/divisione_lavoro.md`, sezione "Convenzioni sui nomi").
Nel codice di questa cartella:

- `data.image_id` → `<tipo>_<nome>` (es. `Burrs_0`): campo `name` dei campioni di test e nome dei
  render (`render_name`). Da confermare con Andrea.
- `data.check_type` → solo `Stains` / `Missing` / `Burrs` in `meta.json` (campo `"type"`). Da
  confermare con Angelo.
- `common.RunConfig.config_label` / `run_name` → colonna `config` di `metrics.csv` e cartella dei
  checkpoint.
