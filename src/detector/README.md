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
