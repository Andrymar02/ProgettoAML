# Divisione del lavoro — progetto AML 2026

Quattro persone, quattro filoni che partono tutti dal giorno 1: Andrea su SplatPose (Parte 1), Angelo sull'editing della splat (Parte 2), Francesco sul detector (Parte 3), Germana su metriche, estensione senza pose e report.

> Versione aggiornata del 21/12/2026 dopo una revisione del piano iniziale. Le modifiche sono raccolte nella sezione **[Aggiornamenti post-review](#aggiornamenti-post-review-21122026)** e poi riportate inline, dove rilevante, nelle sezioni originali.

## Aggiornamenti post-review (21/12/2026)

1. **Punto di taglio esplicito a fine settimana 4.** Il piano puntava a 2 estensioni per il 30L senza un criterio esplicito su quando rinunciarne una. Regola aggiunta: *a fine settimana 4, se Tabella 1 e Tabella 2 non sono congelate, si taglia prima l'Estensione 2 (DINOv2), poi — solo se necessario — si riduce la curva di scaling a 2k invece di 5k.* Decisione presa ora, non sotto pressione in settimana 5.
2. **Estensione 1 non è un compito "ben delimitato".** COLMAP/VGGT + allineamento di scala/frame al ground truth + riaddestrare 4 splat è uno dei passaggi più delicati da debuggare di tutto il progetto, non comparabile a un modulo di metriche. Germana la porta avanti ma con **supporto di Andrea** (stesso script di training della splat, stessa infrastruttura) nei momenti di debug più tecnici, in particolare in settimana 2-3; non è più un filone isolato su Gemini Pro.
3. **Quote GPU condivise.** Quattro persone sulla stessa GPU Colab gratuita nelle settimane 2-4 rischiano di esaurire le quote nei momenti critici. Prima di iniziare: ogni persona prepara un secondo account Google/Colab di backup già pronto (non da cercare al momento del bisogno).
4. **Dataset sintetico: curva di scaling ridotta di default.** Generare 5k+ campioni per classe × 4 classi da subito è pesante in tempo di rendering e spazio Drive. Default: generare fino a **2k campioni per classe**; si sale a 5k solo se il tempo lo permette (vedi punto 1).
5. **Sync settimanali leggeri, oltre all'aggiornamento scritto.** I 3 sync da 30 minuti (fine settimana 1, 2, 4) restano, ma si aggiunge una call veloce di 10 minuti ogni settimana (anche solo audio) per intercettare blocchi che un aggiornamento scritto di 5 righe può non far emergere in tempo.

## Principi anti-stallo e contratto dati del giorno 0

Nessuno aspetta nessuno: ogni persona lavora da subito su dati propri o finti, e si collega agli altri tramite formati di file fissati il giorno 0.

Tre regole:

1. **Contratto dati prima del codice.** Riunione di 1 ora il giorno 0 per fissare cartelle Drive, formati e firme delle funzioni (sotto). Dopo, ognuno può scrivere codice che legge file che ancora non esistono.
2. **Mock prima del reale.** Chi dipende da un output altrui lavora con una versione finta finché quella vera non arriva (es. difetti 2D incollati al posto dei sintetici 3D).
3. **Consegne piccole e presto.** Prima la versione minima su 1 classe, poi le altre classi. Le splat di default si addestrano prima dell'ablation, perché servono a tutti.

### Contratto dati (vale anche come riferimento nel README del repo)

| Artefatto | Produttore | Consumatori | Percorso | Formato |
|---|---|---|---|---|
| Splat defect-free | Andrea | Angelo, Francesco | `splats/<classe>/default/point_cloud.ply` | .ply standard 3DGS |
| Pose di test stimate | Andrea | Francesco, Germana | `poses/<classe>/default/test_poses.pt` | dict `{nome_img: matrice 4×4 c2w}` |
| Riferimenti renderizzati al test | Andrea | Francesco | `renders/<classe>/default/<nome_img>.png` | PNG, stessa risoluzione del test |
| Mappe SplatPose | Andrea | Francesco, Germana | `anomaly_maps/<classe>/default/<nome_img>.npy` | float32 H×W + `scores.csv` |
| Dataset sintetico | Angelo | Francesco | `synthetic/<classe>/<edit_id>/{image,ref,mask}/<vista>.png` + `meta.json` | PNG; maschera binaria 0/255 |
| Modulo metriche | Germana | tutti | `src/metrics.py` | `evaluate(maps, scores, gt_masks, labels) -> dict` |
| Risultati | tutti | Germana (report) | `results/metrics.csv` | una riga per esperimento |

## Ruoli

I tre con Claude prendono i filoni con più codice nuovo e più debugging; Germana prende la regia del report, dove Gemini Pro è un ottimo supporto, più i compiti di metriche ed estensione 1 — quest'ultima con supporto incrociato di Andrea (vedi aggiornamento 2).

| Persona | Strumento | Filone principale | Secondario | Sezioni del report |
|---|---|---|---|---|
| Andrea | Claude | Parte 1: infrastruttura, riproduzione SplatPose, ablation, export di pose/riferimenti/mappe | Estensione 2 lato confronto fisso (DINOv2 al posto di EfficientNet); supporto debug su Estensione 1 | Metodo SplatPose, Tabella 1, qualitativi Parte 1 |
| Angelo | Claude | Parte 2: libreria di editing, maschere, generatore del dataset sintetico | Varianti di realismo (composizione su immagini reali) | Metodo editing, analisi qualitativa dei sintetici |
| Francesco | Claude | Parte 3: teste single e two-stream, training, valutazione, 4 analisi | Estensione 2 lato teste (DINOv2 nelle teste) | Metodo detector, Tabella 2, analisi Parte 3, Estensione 2 |
| Germana | Gemini Pro | Modulo metriche + Estensione 1 (splat senza pose: COLMAP/VGGT, con supporto di Andrea) | Regia del report, Related Work, figure, revisione finale | Intro, Related Work, Estensione 1, Conclusioni, impaginazione |

## Compiti dettagliati per persona

### Andrea — Parte 1 e infrastruttura

- Repo GitHub, cartella Drive condivisa, notebook di setup Colab (mount Drive, clone, install, compilazione rasterizer).
- Far girare SplatPose su 1 classe end-to-end e annotare tempi e memoria.
- **Priorità assoluta:** addestrare le splat di default (210 viste, 30k iter) per Unicorn, Mallard, Owl, Cat e caricarle su Drive.
- Pose di test, riferimenti renderizzati e mappe SplatPose per le 4 classi in config default, nel formato del contratto.
- Riproduzione: Tabella 1 parte alta.
- Ablation: viste (3 valori), iterazioni (3 valori), step di refinement (3 valori). Gli step di refinement si fanno per primi, perché riusano le splat di default.
- Figure qualitative: test / riferimento / mappa, casi buoni e fallimenti.
- Estensione 2, lato fisso: sostituire EfficientNet-B4 con DINOv2 ViT-S/14 nel confronto di SplatPose, stesse 4 classi.
- **Supporto a Germana su Estensione 1** nei momenti di debug tecnico (settimana 2-3): riuso dello script di training della splat, aiuto sull'allineamento di scala/frame delle pose stimate.

### Angelo — Parte 2

- Caricare una splat come tensori (posizioni, scale, rotazioni, opacità, SH) e renderizzarla da una posa di training. Nei primi giorni usare una splat addestrata in proprio su 1 classe (circa 30-40 minuti su T4).
- Selezione di Gaussiani di superficie: filtri su opacità e visibilità, kNN attorno a un seed, stima della normale.
- Operazioni `stain()`, `missing()`, `burr()` con parametri randomizzati.
- Rendering delle maschere (editati bianchi, resto nero; per missing, render dei rimossi prima dell'edit).
- Generatore del dataset: N edit × K viste, con immagine, riferimento, maschera e `meta.json`.
- Consegna v1 (fine settimana 2): 1 classe, tutti e 3 i tipi, almeno 500 campioni.
- Consegna v2: 4 classi, dataset fino a **2k campioni per classe** di default (si sale a 5k solo se il tempo lo permette, vedi aggiornamento 4).
- Analisi qualitativa: griglie per tipo, cosa convince e cosa no, confronto visivo con gli esempi delle figure del paper PAD.
- Variante di realismo: incollare il difetto renderizzato sull'immagine di training reale usando la maschera.

### Francesco — Parte 3

- Dataloader che legge il formato del contratto (immagine, riferimento, maschera).
- Subito, senza aspettare nessuno: dati mock dalle immagini di training (difetti 2D stile CutPaste/DRAEM: patch incollate, macchie di colore, buchi), con riferimento = immagine originale. Servono a sviluppare training e valutazione.
- Estrattore di feature EfficientNet-B4 congelato (stessi layer di SplatPose).
- Testa single-stream e testa two-stream (immagine, riferimento, differenza); loss focal + Dice.
- Augmentation di posa per il two-stream (riferimento renderizzato con piccola perturbazione di posa).
- Script di valutazione sul test MAD-Sim con pose e riferimenti di Andrea; Tabella 2.
- Le 4 analisi: per tipo di difetto, tipi non visti, scaling (100 → 2k, poi eventualmente 5k), cross-object 4×4.
- Fusione mappa SplatPose + mappa appresa e analisi dei falsi positivi.
- Estensione 2, lato teste: stesse due teste con feature DINOv2.

### Germana — Metriche, Estensione 1, report

- Settimana 1: `src/metrics.py` con Image AUROC, Pixel AUROC e AUPRO; verificare che dia gli stessi numeri del codice SplatPose su una classe. È il modulo che usano tutti.
- Script che legge `results/metrics.csv` e genera le tabelle del report (LaTeX o Markdown).
- Estensione 1: stimare le pose delle immagini di training con COLMAP e con VGGT (o MASt3R), allineare alla scala/frame del GT, misurare l'errore di posa. **Compito tecnicamente impegnativo** (non "ben delimitato" come nella prima versione del piano): chiedere supporto ad Andrea sul debug quando serve, non aspettare di essere bloccata a lungo.
- Addestrare le splat con pose stimate sulle 4 classi (stesso script di Andrea) e far girare la detection; tabella di confronto pose date vs stimate.
- Report: struttura e template (LaTeX/Overleaf), Introduzione, Related Work, Estensione 1, Conclusioni.
- Revisione finale: ogni domanda del testo ha una risposta esplicita; uniformità di figure e tabelle.

## Piano settimana per settimana

Il piano dura 6 settimane; se la scadenza è diversa si comprimono o allungano le settimane 3-5. In ogni settimana tutti e quattro hanno lavoro che non dipende da chi è in ritardo.

| Settimana | Andrea | Angelo | Francesco | Germana |
|---|---|---|---|---|
| 0 (1 giorno) | Riunione contratto dati; repo + Drive + notebook setup; **preparare account Colab di backup** | Riunione; lettura 3DGS (struttura dei tensori); **preparare account Colab di backup** | Riunione; lettura DRAEM/PatchCore; **preparare account Colab di backup** | Riunione; template del report; **preparare account Colab di backup** |
| 1 | SplatPose su 1 classe; splat default delle 4 classi su Drive | Splat propria su 1 classe; caricamento tensori e rendering; selezione superficie | Dati mock 2D; dataloader; backbone congelato | `metrics.py` verificato; setup COLMAP/VGGT |
| 2 | Pose, riferimenti e mappe default delle 4 classi; Tabella 1 alta | stain/missing/burr + maschere; dataset v1 (1 classe) | Teste single e two-stream addestrate su mock; script di valutazione | Pose stimate per 4 classi + errore di posa (con supporto Andrea se serve); Related Work |
| 3 | Ablation step di refinement e iterazioni | Dataset v2 (4 classi, fino a 2k/classe); prime griglie qualitative | Training su sintetici v1 → v2; prima Tabella 2 | Splat con pose stimate; detection Estensione 1 |
| 4 | Ablation viste; Estensione 2 lato fisso (DINOv2) | Variante di realismo (composizione); eventuale estensione dataset a 5k se in anticipo | Analisi per tipo, tipi non visti, scaling, cross-object | Tabella Estensione 1; script tabelle da CSV |
| **4 — checkpoint di taglio** | **Risultati core (Tabella 1 e 2) devono essere congelati da qui.** Se non lo sono: si taglia prima l'Estensione 2, poi (solo se necessario) si limita lo scaling a 2k. | | | |
| 5 | Figure qualitative Parte 1; scrittura sezioni | Analisi qualitativa approfondita; scrittura sezioni | Estensione 2 lato teste; fusione; falsi positivi; scrittura | Integrazione del report; Intro e Conclusioni |
| 6 | Pulizia notebook e README | Pulizia notebook | Pulizia notebook | Revisione finale, controllo riproducibilità, consegna |

Punti di sincronizzazione: call di 30 minuti a fine settimana 1 (splat e metriche pronte), fine settimana 2 (dataset v1 e riferimenti di test pronti), fine settimana 4 (risultati congelati, checkpoint di taglio, si inizia a scrivere) — più una call veloce di 10 minuti ogni settimana (vedi aggiornamento 5).

## Dipendenze, sblocchi e piani B

Ci sono solo tre passaggi di consegna reali; per ognuno chi aspetta ha già un lavoro alternativo che non si butta.

| Dipendenza | Chi aspetta | Quando serve | Cosa fa nel frattempo | Piano B se c'è ritardo |
|---|---|---|---|---|
| Splat di default (Andrea) | Angelo, Germana | Fine settimana 1 | Angelo usa una splat addestrata in proprio; Germana lavora sulle pose stimate, che non richiedono splat | Angelo addestra da solo le 4 splat con lo stesso script e config |
| Dataset sintetico v1 (Angelo) | Francesco | Fine settimana 2 | Training e valutazione su difetti mock 2D | Francesco usa solo lo stain (il più semplice), fatto da Angelo per primo |
| Pose, riferimenti e mappe di test (Andrea) | Francesco | Fine settimana 2 | Validazione su split sintetico tenuto da parte | Andrea consegna prima 1 classe, poi le altre; la Tabella 2 si riempie classe per classe |
| Metriche (Germana) | tutti | Fine settimana 1 | Si usano le metriche del codice SplatPose | Andrea adatta le metriche di SplatPose come modulo comune |
| **Quote GPU condivise** | tutti | Settimane 2-4 | **Ogni persona ha già un secondo account Colab pronto (vedi aggiornamento 3), nessuno lo cerca all'ultimo momento** | Si sposta il job lungo in corso sull'account di backup della stessa persona, non si aspetta che si liberi la quota |

Se Colab si disconnette, si perde solo la fase corrente: ogni output va su Drive appena prodotto. Se le quote GPU di qualcuno finiscono, si spostano i job lunghi (training splat, ablation) su un altro account del gruppo, già pronto da inizio progetto.

## Regole di collaborazione

- **Un branch per persona** (`andrea/part1`, `angelo/part2`, `francesco/part3`, `germana/ext1`), merge su `main` dopo una revisione veloce di un altro membro.
- **Il test set non si tocca** fuori dagli script di valutazione: niente scelte di iperparametri guardando le metriche di test. Le scelte si fanno sullo split sintetico di validazione.
- **Ogni risultato va in `results/metrics.csv`** con config e autore; niente numeri solo nelle chat.
- **Figure con stile unico** (stessa colormap per le mappe, stesso ordine dei pannelli) definito da Germana in settimana 1.
- **Uso degli assistenti:** Andrea, Angelo e Francesco possono passare a Claude il documento delle specifiche e il contratto dati come contesto. Germana fa lo stesso con Gemini Pro. Ognuno deve però saper spiegare all'orale ogni parte del codice che consegna.
- **Aggiornamento settimanale** di 5 righe per persona nel gruppo: fatto, prossimo, bloccato da — più la call veloce di 10 minuti (vedi aggiornamento 5).
