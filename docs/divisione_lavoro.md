# Divisione del lavoro — progetto AML 2026

Quattro persone, quattro filoni che partono tutti dal giorno 1: Andrea su SplatPose (Parte 1), Angelo sull'editing della splat (Parte 2), Francesco sul detector (Parte 3), Germana su metriche, estensione senza pose e report.

> Versione del 23/12/2026: piano **compresso per la consegna del 15 gennaio 2027** (circa 3 settimane e mezza, festività incluse). Struttura, ruoli e contratto dati non cambiano; cambiano date, ordine di alcune attività e cosa è opzionale. Le modifiche sono raccolte in **[Compressione al 15 gennaio](#compressione-al-15-gennaio-23122026)**; la revisione precedente resta in **[Aggiornamenti post-review](#aggiornamenti-post-review-21122026)**, con i riferimenti temporali già aggiornati.

## Compressione al 15 gennaio (23/12/2026)

Il piano originale durava 6 settimane; ne abbiamo circa 3,5, con capacità ridotta il 25-26 dicembre e l'1 gennaio. Per rientrare senza toccare la struttura:

1. **Quattro fasi al posto di sei settimane.** Le vecchie settimane 1+2 diventano la Fase 1 (24-30 dic), le 3+4 la Fase 2 (31 dic - 6 gen), la 5 la Fase 3 (7-12 gen), la 6 la Fase 4 (13-15 gen). Il checkpoint di taglio passa da "fine settimana 4" a **martedì 6 gennaio**.
2. **Ablation più economica, stessi requisiti (≥ 3 valori per aspetto).**
   - *Iterazioni GS:* le splat di default salvano i checkpoint a 7k, 15k e 30k iterazioni, quindi l'ablation non richiede nessun training in più.
   - *Step di refinement:* riusano le splat di default, come prima.
   - *Viste:* il default (210) conta come uno dei 3 valori, quindi bastano 2 valori in più × 4 classi = 8 training, distribuiti sugli account di backup.
3. **Estensione 1 con un solo metodo di stima delle pose.** Entro il 28 dic Germana prova VGGT e COLMAP su 1 classe e sceglie quello che funziona; il secondo metodo si aggiunge solo se avanza tempo. La traccia chiede "COLMAP *oppure* VGGT/MASt3R", quindi uno basta.
4. **Dataset sintetico fermo a 2k campioni per classe.** Il passaggio a 5k esce dal piano. La curva di scaling diventa 100 → 500 → 2k.
5. **Opzionali espliciti**, da fare solo dopo il checkpoint e solo se c'è tempo: Estensione 2 (DINOv2), variante di realismo (composizione su immagini reali), fusione mappa SplatPose + mappa appresa. L'Estensione 1 copre da sola il requisito di "almeno un'estensione".
6. **La scrittura parte prima.** Related Work e Metodo si scrivono già in Fase 1-2; in Fase 3 ognuno scrive le proprie sezioni man mano che chiude i risultati. Le bozze sono pronte il 10 gen, il testo si congela il 12 gen.
7. **Sync più fitti e più brevi.** Il calendario completo è nella sezione [Piano per fasi](#piano-per-fasi-23-dicembre--15-gennaio).

## Aggiornamenti post-review (21/12/2026)

1. **Punto di taglio esplicito** (ora fissato al **6 gennaio**, vedi compressione punto 1). Il piano puntava a 2 estensioni per il 30L senza un criterio esplicito su quando rinunciarne una. La regola: *se al checkpoint Tabella 1 e Tabella 2 non sono congelate, si taglia prima l'Estensione 2 (DINOv2), poi gli altri opzionali (variante di realismo, fusione).* La decisione è presa ora, non sotto pressione a ridosso della consegna.
2. **Estensione 1 non è un compito "ben delimitato".** Pose stimate + allineamento di scala/frame al ground truth + riaddestrare 4 splat è uno dei passaggi più delicati da debuggare di tutto il progetto, non paragonabile a un modulo di metriche. Germana la porta avanti con il **supporto di Andrea** (stesso script di training della splat, stessa infrastruttura) nei momenti di debug più tecnici, in particolare in Fase 1-2; non è più un filone isolato su Gemini Pro.
3. **Quote GPU condivise.** Quattro persone sulla stessa GPU Colab gratuita in Fase 1-2 rischiano di esaurire le quote nei momenti critici. Prima di iniziare, ogni persona prepara un secondo account Google/Colab di backup già pronto, invece di cercarlo al momento del bisogno.
4. **Dataset sintetico: 2k campioni per classe** (il 5k è stato tolto, vedi compressione punto 4). Generare 5k+ campioni per classe × 4 classi pesa troppo in tempo di rendering e spazio Drive.
5. **Sync leggeri, oltre all'aggiornamento scritto.** Restano le call di sync. Le call brevi servono a intercettare i blocchi che un aggiornamento scritto di 5 righe può non far emergere in tempo (calendario nel piano per fasi).

## Principi anti-stallo e contratto dati del giorno 0

Nessuno aspetta nessuno: ogni persona lavora da subito su dati propri o finti, e si collega agli altri tramite formati di file fissati il giorno 0.

Tre regole:

1. **Contratto dati prima del codice.** Il giorno 0 una riunione di 1 ora fissa cartelle Drive, formati e firme delle funzioni (sotto). Dopo, ognuno può scrivere codice che legge file che ancora non esistono.
2. **Mock prima del reale.** Chi dipende dall'output di un altro lavora con una versione finta finché quella vera non arriva (es. difetti 2D incollati al posto dei sintetici 3D).
3. **Consegne piccole e presto.** Prima la versione minima su 1 classe, poi le altre classi. Le splat di default si addestrano prima dell'ablation, perché servono a tutti.

### Contratto dati (vale anche come riferimento nel README del repo)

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

### Convenzioni sui nomi

Valgono per tutti i file del contratto. Proposte da Francesco il 24/12: Andrea (punti 3-4) e
Angelo (punto 2) segnalino subito se qualcosa non va per il loro codice, prima di scriverlo.
Il punto 2 è stato aggiornato il 26/12 (cartella `clean/` e `ref` a posa perturbata, dopo il Q&A
con il TA).

1. **`<classe>`**: il codice della cartella MAD-Sim, es. `02Unicorn`, `03Mallard`, `07Owl`,
   `16Cat` (lo stesso di `run_class.py --class`).
2. **Tipi di difetto**: esattamente i nomi delle cartelle di test di MAD, `Stains`, `Missing`,
   `Burrs` (più `good` per le immagini normali), ovunque: mock, dataset sintetico, analisi.
   - `meta.json` di ogni edit ha due campi obbligatori: `"type"`, con uno di questi tre valori, e
     `"ref_perturbation"` (vedi sotto). Gli altri campi sono liberi. Esempio:
     `{"type": "Stains", "ref_perturbation": {"0": {"rot_deg": 1.3, "trans_frac": 0.011}, "1": {...}}}`.
   - `<edit_id>`: nome di cartella libero, unico nella classe.
   - Una vista è un file `<vista>.png` con lo **stesso nome** in `image/`, `clean/`, `ref/` e
     `mask/`; le quattro immagini hanno la stessa risoluzione. Per una vista con posa di camera
     `P` (matrice c2w):

     | Cartella | Contenuto | Posa | Splat |
     |---|---|---|---|
     | `image/` | render con il difetto | `P` | splat editata |
     | `mask/` | maschera del difetto, un canale, 0/255, allineata pixel per pixel a `image` | `P` | — |
     | `clean/` | render senza il difetto: differisce da `image` solo dentro la maschera | `P` | la stessa splat, prima dell'edit |
     | `ref/` | riferimento per il detector two-stream | `P'` (perturbata) | `splats/<classe>/default` (Andrea) |

   - **Perché `ref` è a una posa perturbata.** Al test SplatPose renderizza il riferimento alla
     posa *stimata*, che ha un piccolo errore: immagine e riferimento non sono mai allineati
     perfettamente. Se nel training fossero allineati, la testa two-stream imparerebbe che
     "qualsiasi differenza = difetto" e al test darebbe falsi allarmi su ogni disallineamento.
     Il TA lo ha chiesto esplicitamente nel Q&A: gli errori di allineamento vanno simulati nel
     training, per esempio perturbando le pose. `ref` quindi **non** è allineato pixel per pixel a
     `image`, ed è voluto; `clean` invece lo è, e serve a Francesco per i campioni normali
     (`clean` come immagine, `ref` come riferimento, maschera vuota).
   - **Come si ottiene `P'` da `P`**, una volta per vista:
     - rotazione della camera attorno a un asse con direzione casuale (uniforme sulla sfera), di
       un angolo uniforme in [0°, 2°], applicata nel frame della camera: `R' = R · ΔR`;
     - traslazione del centro della camera di un vettore con direzione casuale e lunghezza
       uniforme in [0, 0,02·d], dove d è la distanza tra il centro della camera e il centro
       dell'oggetto;
     - estrazione con un generatore a seed fisso, indipendente per edit e per vista, così il
       dataset si rigenera identico;
     - i due valori estratti vanno in `meta.json`, in `"ref_perturbation"`, con la vista come
       chiave: `rot_deg` (gradi) e `trans_frac` (lunghezza della traslazione / d).
   - I limiti 2° e 0,02·d sono fissati a priori e **non** si tarano sul test MAD (vincolo del
     progetto). Si cambiano solo d'accordo con Francesco, e non dopo la v2: la Tabella 2 deve
     usare un solo dataset.
   - Vale già dalla v1 (30 dic). Se per la v1 la perturbazione non è pronta, Angelo consegna
     `ref` = render della splat di default alla posa `P`, con `rot_deg = 0` e `trans_frac = 0`
     in `meta.json`. In quel caso, e solo in quello, Francesco applica al `ref` il jitter 2D del
     suo dataloader (`src/detector/augment.py`) come sostituto.
   - Se Angelo genera i difetti con una splat più fine (il TA lo permette), `image` e `clean`
     vengono da quella splat, `ref` sempre dalla splat di default: è quella che SplatPose
     renderizza al test.
3. **`<id_img>`, id di un'immagine di test**: `<tipo>_<nome>`, es. `Burrs_0`, `good_12`. Serve
   perché MAD-Sim ripete i nomi dei file tra le cartelle (`test/Burrs/0.png`, `test/good/0.png`,
   ...). È la stessa chiave in `renders/` (`Burrs_0.png`), `anomaly_maps/` (`Burrs_0.npy`),
   `test_poses.pt` e `scores.csv`.
4. **Risoluzione di render e mappe: da decidere.** SplatPose calcola mappe e metriche a 224×224;
   il contratto oggi dice "stessa risoluzione del test" (800×800).
5. **`results/metrics.csv`**:
   - `classe` = codice MAD (punto 1);
   - `parte` = `parteN_<esperimento>`, es. `parte1_riproduzione`, `parte3_tabella2`,
     `parte3_tipi`, `parte3_scaling`, `parte3_crossobject`;
   - `config` = etichetta della variante, es. `default`, `iters_15k`,
     `two_stream_synthetic_all_full_s0`;
   - `data` in formato ISO (`2026-12-24`); `autore` = nome.
6. **Checkpoint del detector**: `checkpoints/detector/<classe>_<config>/` con pesi e
   `config.json`; `<config>` = `<single|two>_stream_<mock|synthetic>_<tipi|all>_<n|full>_s<seed>`.

## Ruoli

I tre che usano Claude prendono i filoni con più codice nuovo e più debugging. Germana prende la regia del report, dove Gemini Pro è un ottimo supporto, più le metriche e l'Estensione 1; su quest'ultima ha il supporto di Andrea (vedi aggiornamento 2).

| Persona | Strumento | Filone principale | Secondario | Sezioni del report |
|---|---|---|---|---|
| Andrea | Claude | Parte 1: infrastruttura, riproduzione SplatPose, ablation, export di pose/riferimenti/mappe | Estensione 2 lato confronto fisso (DINOv2 al posto di EfficientNet, *opzionale*); supporto debug su Estensione 1 | Metodo SplatPose, Tabella 1, qualitativi Parte 1 |
| Angelo | Claude | Parte 2: libreria di editing, maschere, generatore del dataset sintetico | Variante di realismo (composizione su immagini reali, *opzionale*) | Metodo editing, analisi qualitativa dei sintetici |
| Francesco | Claude | Parte 3: teste single e two-stream, training, valutazione, 4 analisi | Estensione 2 lato teste (DINOv2 nelle teste, *opzionale*) | Metodo detector, Tabella 2, analisi Parte 3, Estensione 2 |
| Germana | Gemini Pro | Modulo metriche + Estensione 1 (splat senza pose, un solo metodo tra VGGT e COLMAP, con supporto di Andrea) | Regia del report, Related Work, figure, revisione finale | Intro, Related Work, Estensione 1, Conclusioni, impaginazione |

## Compiti dettagliati per persona

### Andrea — Parte 1 e infrastruttura

- Repo GitHub, cartella Drive condivisa, notebook di setup Colab (mount Drive, clone, install, compilazione rasterizer).
- Far girare SplatPose su 1 classe end-to-end e annotare tempi e memoria.
- **Priorità assoluta (entro il 28 dic):** addestrare le splat di default (210 viste, 30k iter) per Unicorn, Mallard, Owl e Cat e caricarle su Drive. **Salvare anche i checkpoint a 7k e 15k iterazioni**: servono per l'ablation sulle iterazioni.
- Pose di test, riferimenti renderizzati e mappe SplatPose per le 4 classi in config default, nel formato del contratto (entro il 2 gen; prima 1 classe, poi le altre).
- Riproduzione: parte alta della Tabella 1.
- Ablation, con 3 valori per aspetto e il default come uno dei tre:
  1. step di refinement (riusa le splat di default, si fa per primo);
  2. iterazioni (riusa i checkpoint 7k/15k/30k);
  3. viste (2 valori ridotti × 4 classi = 8 training, sugli account di backup).
- Figure qualitative: test / riferimento / mappa, casi buoni e fallimenti.
- *Opzionale dopo il checkpoint:* Estensione 2 lato fisso, cioè sostituire EfficientNet-B4 con DINOv2 ViT-S/14 nel confronto di SplatPose, sulle stesse 4 classi.
- **Supporto a Germana sull'Estensione 1** nei momenti di debug tecnico (Fase 1-2): riuso dello script di training della splat, aiuto sull'allineamento di scala/frame delle pose stimate.

### Angelo — Parte 2

- Caricare una splat come tensori (posizioni, scale, rotazioni, opacità, SH) e renderizzarla da una posa di training. Nei primi giorni usare una splat addestrata in proprio su 1 classe (circa 30-40 minuti su T4, da lanciare il 23-24 dic).
- Selezione di Gaussiani di superficie: filtri su opacità e visibilità, kNN attorno a un seed, stima della normale.
- Operazioni `stain()`, `missing()`, `burr()` con parametri randomizzati. Lo `stain()` viene per primo, perché è anche il piano B di Francesco.
- Rendering delle maschere: Gaussiani editati in bianco, il resto in nero; per missing, render dei Gaussiani rimossi prima dell'edit.
- Generatore del dataset: N edit × K viste, ciascuno con `image`, `clean`, `ref`, `mask` e `meta.json` (formato esatto in **Convenzioni sui nomi**, punto 2).
- Riferimento a posa perturbata: `ref` è il render della splat di default a una posa `P'` ottenuta da `P` con una rotazione casuale fino a 2° e una traslazione fino al 2% della distanza camera-oggetto, per simulare l'errore di posa di SplatPose al test. La perturbazione di ogni vista va salvata in `meta.json`.
- Consegna v1 (**entro il 30 dic**): 1 classe, tutti e 3 i tipi, almeno 500 campioni.
- Consegna v2 (**entro il 3 gen**): 4 classi, **2k campioni per classe**.
- Analisi qualitativa, che la traccia chiede approfondita: griglie per tipo, cosa convince e cosa no, confronto visivo con gli esempi delle figure del paper PAD.
- *Opzionale dopo il checkpoint:* variante di realismo, cioè incollare il difetto renderizzato sull'immagine di training reale usando la maschera.

### Francesco — Parte 3

- Dataloader che legge il formato del contratto (immagine, riferimento, maschera).
- Subito, senza aspettare nessuno: dati mock generati dalle immagini di training (difetti 2D stile CutPaste/DRAEM: patch incollate, macchie di colore, buchi), con riferimento = immagine originale. Servono a sviluppare training e valutazione.
- Estrattore di feature EfficientNet-B4 congelato (stessi layer di SplatPose).
- Testa single-stream e testa two-stream (immagine, riferimento, differenza); loss focal + Dice.
- Disallineamento del riferimento per il two-stream: sui sintetici arriva già dal dataset di Angelo (`ref` a posa perturbata, vedi **Convenzioni sui nomi**, punto 2); i campioni normali sono `clean` + `ref`. Il jitter 2D di `src/detector/augment.py` si usa sui mock e, sui sintetici, solo se `meta.json` riporta `rot_deg = trans_frac = 0`.
- Script di valutazione sul test MAD-Sim con le pose e i riferimenti di Andrea; Tabella 2.
- Le 4 analisi: per tipo di difetto, tipi non visti (leave-one-type-out), scaling (100 → 500 → 2k), cross-object 4×4 (4 training, 16 valutazioni).
- Analisi dei falsi positivi (qualitativa, sulle mappe già calcolate): risponde direttamente alla domanda della traccia sui "falsi allarmi".
- *Opzionale dopo il checkpoint:* fusione mappa SplatPose + mappa appresa; Estensione 2 lato teste (stesse due teste con feature DINOv2).

### Germana — Metriche, Estensione 1, report

- **Entro il 27 dic:** `src/metrics.py` con Image AUROC, Pixel AUROC e AUPRO, verificato contro i numeri del codice SplatPose su una classe. È il modulo che usano tutti.
- Script che legge `results/metrics.csv` e genera le tabelle del report (LaTeX o Markdown).
- Estensione 1:
  - **entro il 28 dic**, provare VGGT e COLMAP su 1 classe e scegliere un metodo;
  - stimare le pose delle immagini di training delle 4 classi;
  - allineare le pose a scala e frame del GT e misurare l'errore di posa.

  È un **compito tecnicamente impegnativo**: chiedere supporto ad Andrea sul debug quando serve, senza aspettare di restare bloccata a lungo.
- Addestrare le splat con pose stimate sulle 4 classi (stesso script di Andrea) e far girare la detection; tabella di confronto pose date vs stimate.
- Report: struttura e template (LaTeX/Overleaf), Introduzione, Related Work, Estensione 1, Conclusioni.
- Revisione finale: ogni domanda del testo ha una risposta esplicita; figure e tabelle sono uniformi.

## Piano per fasi (23 dicembre → 15 gennaio)

Le fasi comprimono le 6 settimane del piano originale. In ogni fase tutti e quattro hanno lavoro che non dipende da chi è in ritardo. Il 25-26 dic e l'1 gen si conta su capacità ridotta: i job lunghi (training delle splat, generazione del dataset) si lanciano prima e girano in quei giorni.

| Fase | Andrea | Angelo | Francesco | Germana |
|---|---|---|---|---|
| **0 — Avvio** (23-24 dic) | Riunione contratto dati; repo + Drive + notebook di setup; **account Colab di backup** | Riunione; lettura 3DGS (struttura dei tensori); lancio della splat propria su 1 classe; **account Colab di backup** | Riunione; lettura DRAEM/PatchCore; inizio dati mock 2D e dataloader; **account Colab di backup** | Riunione; template del report; inizio `metrics.py`; **account Colab di backup** |
| **1 — Pipeline base** (25-30 dic) | SplatPose su 1 classe; splat default delle 4 classi su Drive con checkpoint 7k/15k/30k (**28 dic**); avvio di pose/riferimenti/mappe | Caricamento tensori e rendering; selezione superficie; stain → missing → burr + maschere; **dataset v1 (30 dic)** con `clean/` e `ref` a posa perturbata | Backbone congelato; teste single e two-stream addestrate su mock; script di valutazione | `metrics.py` verificato (**27 dic**); scelta VGGT/COLMAP su 1 classe (**28 dic**); Related Work |
| **2 — Risultati core** (31 dic - 6 gen) | Pose/riferimenti/mappe 4 classi (**2 gen**); Tabella 1 alta; ablation refinement → iterazioni → viste | **Dataset v2 (3 gen)**; prime griglie qualitative; bozza del Metodo editing | Training su v1 → v2; Tabella 2; analisi per tipo, tipi non visti, scaling, cross-object | Pose stimate 4 classi + errore di posa (con Andrea); splat con pose stimate; detection; Tabella Estensione 1 |
| **Checkpoint di taglio — 6 gen** | **Tabella 1, Tabella 2 e Tabella Estensione 1 congelate.** Se non lo sono, si salta l'Estensione 2 e gli altri opzionali, e la Fase 3 va tutta su completamento e scrittura. | | | |
| **3 — Analisi e scrittura** (7-12 gen) | Figure qualitative Parte 1; *Estensione 2 lato fisso se il checkpoint è passato*; sezioni del report | Analisi qualitativa approfondita; *variante di realismo se avanza tempo*; sezioni del report | Chiusura delle 4 analisi; falsi positivi; *Estensione 2 lato teste / fusione se il checkpoint è passato*; sezioni del report | Script tabelle da CSV; integrazione del report; Intro e Conclusioni. **Bozze di tutti entro il 10 gen, testo congelato il 12 gen** |
| **4 — Chiusura** (13-15 gen) | Pulizia notebook e README; rilettura delle proprie sezioni | Pulizia notebook; rilettura | Pulizia notebook; rilettura | Revisione finale, controllo riproducibilità, **consegna 15 gen** |

Punti di sincronizzazione:

- **Call da 30 minuti:**
  - 27 dic: metriche pronte, splat in arrivo;
  - 30 dic: dataset v1 e prima classe di riferimenti pronti;
  - 6 gen: checkpoint di taglio, risultati congelati;
  - 12 gen: report congelato.
- **Call da 10 minuti** (anche solo audio): 2 gen e 9 gen, più l'aggiornamento scritto ogni 2-3 giorni.

## Dipendenze, sblocchi e piani B

I passaggi di consegna reali sono pochi; per ognuno, chi aspetta ha già un lavoro alternativo che non si butta.

| Dipendenza | Chi aspetta | Quando serve | Cosa fa nel frattempo | Piano B se c'è ritardo |
|---|---|---|---|---|
| Splat di default (Andrea) | Angelo, Germana | 28 dic | Angelo usa una splat addestrata in proprio; Germana lavora sulle pose stimate, che non richiedono splat | Angelo addestra da solo le 4 splat con lo stesso script e la stessa config |
| Dataset sintetico v1 (Angelo) | Francesco | 30 dic | Training e valutazione su difetti mock 2D | Francesco usa solo lo stain (il più semplice), che Angelo fa per primo |
| Pose, riferimenti e mappe di test (Andrea) | Francesco | 2 gen | Validazione su uno split sintetico tenuto da parte | Andrea consegna prima 1 classe, poi le altre; la Tabella 2 si riempie classe per classe |
| Metriche (Germana) | tutti | 27 dic | Si usano le metriche del codice SplatPose | Andrea adatta le metriche di SplatPose come modulo comune |
| **Quote GPU condivise** | tutti | Fase 1-2 | **Ogni persona ha già un secondo account Colab pronto (vedi aggiornamento 3)** | Il job lungo in corso si sposta sull'account di backup della stessa persona, senza aspettare che la quota si liberi |

Se Colab si disconnette, si perde solo la fase corrente, perché ogni output va su Drive appena prodotto. Se le quote GPU di qualcuno finiscono, i job lunghi (training delle splat, ablation sulle viste) si spostano su un altro account del gruppo, già pronto da inizio progetto.

## Regole di collaborazione

- **Un branch per persona** (`andrea/part1`, `angelo/part2`, `francesco/part3`, `germana/ext1`), merge su `main` dopo una revisione veloce di un altro membro.
- **Il test set non si tocca** fuori dagli script di valutazione: niente scelte di iperparametri guardando le metriche di test. Le scelte si fanno sullo split sintetico di validazione.
- **Ogni risultato va in `results/metrics.csv`** con config e autore; niente numeri solo nelle chat.
- **Figure con stile unico** (stessa colormap per le mappe, stesso ordine dei pannelli), definito da Germana entro il 27 dic.
- **Uso degli assistenti:** Andrea, Angelo e Francesco possono passare a Claude il documento delle specifiche e il contratto dati come contesto; Germana fa lo stesso con Gemini Pro. Ognuno deve però saper spiegare all'orale ogni parte del codice che consegna.
- **Aggiornamento scritto ogni 2-3 giorni**, 5 righe per persona nel gruppo (fatto, prossimo, bloccato da), più le call brevi del piano per fasi.
