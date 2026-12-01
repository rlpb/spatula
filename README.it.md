<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/hero-dark.png">
  <img src="docs/hero-light.png" alt="SPATULA: la prontezza calcolata dal modello per un pancake reale, dalla pastella alla cottura completa, con gli avvisi FLIP e DONE, per la camera dall'alto e quella angolata" width="100%">
</picture>

[![CI](https://github.com/spatula-ai/spatula/actions/workflows/ci.yml/badge.svg)](https://github.com/spatula-ai/spatula/actions/workflows/ci.yml)
[![Licenza: Apache 2.0](https://img.shields.io/badge/licenza-Apache%202.0-black.svg)](LICENSE)
[![Paper](https://img.shields.io/badge/paper-PDF-B31B1B.svg)](paper/SPATULA_paper.pdf)
[![Slide](https://img.shields.io/badge/slide-PDF-E8622A.svg)](presentation/SPATULA_presentation.pdf)
[![Python 3.10-3.13](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue.svg)](app/requirements.txt)
[![Pancake Live: Windows](https://img.shields.io/badge/Pancake%20Live-Windows-lightgrey.svg)](#pancake-live)

**Segmentation-based Pancake Assessment using Temporal Understanding and Lifecycle Analytics**

[Paper](#paper) · [Slide](presentation/SPATULA_presentation.pdf) · [Come funziona](#come-funziona) · [Risultati](#risultati) · [Dataset](#dataset) · [Pancake Live](#pancake-live) · [English](README.md)

</div>

---

SPATULA guarda un pancake attraverso una sola camera e ti dice **quando
girarlo** e **quando è pronto**. Una YOLO11s-seg addestrata da noi trova il
pancake in ogni fotogramma, una ResNet-18 congelata codifica i ritagli degli
ultimi dodici secondi e una Temporal Convolutional Network causale li
trasforma in cinque previsioni: la fase di cottura, l'avanzamento del lato
corrente, il tempo che manca al flip e alla fine, e un segnale di prontezza che
comanda l'avviso a schermo.

Il modello è stato addestrato su un nostro dataset di **111 pancake, ognuno
ripreso contemporaneamente da una camera dall'alto e da una angolata**. Una
loss di consistenza chiede alle due viste dello stesso istante di dare la
stessa risposta, così in uso basta una camera sola e la sua posizione non
conta. Il grafico qui sopra mostra l'idea su un campione reale: la curva
continua e quella tratteggiata sono lo stesso pancake visto dalle due camere,
elaborate dal modello separatamente, e i loro avvisi arrivano a meno di un
secondo l'uno dall'altro.

> [!NOTE]
> SPATULA è nato nel 2026 come progetto universitario per l'esame di
> **AI-LAB** (Computer Vision, Signal Processing and Natural Language
> Processing) del corso di laurea in **Applied Computer Science and Artificial
> Intelligence (ACSAI)** della **Sapienza Università di Roma**. Il
> [paper](paper/SPATULA_paper.pdf) e la
> [presentazione](presentation/SPATULA_presentation.pdf) in questo repository
> sono quelli consegnati per l'esame, senza modifiche.

## Paper

<div align="center">
<a href="paper/SPATULA_paper.pdf"><img src="docs/paper-pages.png" alt="Le sei pagine del paper SPATULA" width="100%"></a>

**[SPATULA: Segmentation-based Pancake Assessment using Temporal Understanding and Lifecycle Analytics](paper/SPATULA_paper.pdf)**
<br>
Federico Carattoli, Alessandro Cattaneo · Sapienza Università di Roma · 2026

[**Leggi il paper (PDF)**](paper/SPATULA_paper.pdf) · [Slide (PDF)](presentation/SPATULA_presentation.pdf) · [Citare](#citare)

</div>

> **Abstract** (il paper è in inglese, qui tradotto). Presentiamo SPATULA, un
> sistema di visione artificiale in tempo reale che osserva un pancake mentre
> cuoce in padella con una sola camera e ne prevede il ciclo di cottura: in
> quale fase si trova (primo lato, flip, secondo lato), quanto è avanzato,
> quanti secondi mancano al momento ideale per girarlo e per toglierlo, e un
> segnale binario di prontezza che fa scattare l'avviso "gira ora" / "pronto".
> La pipeline addestra prima una rete di segmentazione YOLO11s-seg per
> localizzare e ritagliare il pancake, poi passa brevi clip temporali di
> ritagli a un modello multi-task CNN+TCN, con un backbone ResNet-18 ImageNet
> congelato seguito da una Temporal Convolutional Network causale. Abbiamo
> raccolto un dataset originale di 111 pancake ripresi contemporaneamente da
> una vista dall'alto e da una angolata (222 video sincronizzati) e annotato
> quattro eventi del ciclo per ogni pancake. La novità principale è una loss di
> consistenza fra le viste dall'alto e angolata, che spinge verso previsioni
> coerenti fra i punti di vista: il modello si addestra con entrambe le viste
> ma lavora con una sola camera, in posizione qualsiasi. Su un test split
> disgiunto per pancake, SPATULA raggiunge il 93,0% di accuratezza della fase,
> un MAE dell'avanzamento di 0,161 e una F1 della prontezza calibrata di 0,65
> sui campioni di flip e di fine cottura, superando nettamente le baseline
> banali. La segmentazione raggiunge un mAP@[.5:.95] della maschera di 0,947.
> Un test di cottura dal vivo ha prodotto avvisi stabili per il flip e il
> ritiro e un pancake cotto come si deve.

<div align="center">
<img src="docs/timelapse.gif" alt="Timelapse del pancake campione 056, vista dall'alto e angolata affiancate, dalla pastella alla cottura completa" width="560">
<br>
<sub>Pancake campione 056, camera dall'alto e angolata, velocità 20x.</sub>
</div>

## Cosa c'è nel repository

| Cartella | Contenuto |
| --- | --- |
| [`paper/`](paper/) | Il paper consegnato (6 pagine, PDF). |
| [`presentation/`](presentation/) | La presentazione d'esame (22 slide, PDF). |
| [`app/`](app/) | **Pancake Live**, l'app desktop per Windows che usa i modelli addestrati su una webcam o un video, pesi inclusi. |
| [`training/`](training/) | La pipeline di addestramento descritta nel paper: segmentazione, dataset di ritagli, modello CNN+TCN. |
| [`dataset/`](dataset/) | Tre pancake campione, in entrambe le viste, con le annotazioni, e la descrizione del dataset completo. |
| [`tools/`](tools/) | Gli script che producono ogni immagine di questo README a partire dai dati qui sopra. |
| [`docs/`](docs/) | Le immagini. |

## Come funziona

<div align="center">
<img src="docs/pipeline.png" alt="Un istante reale attraverso la pipeline: fotogramma con il riquadro YOLO, il ritaglio, i dodici ritagli degli ultimi dodici secondi, i valori delle cinque teste e l'app che mostra FLIP" width="100%">
<br>
<sub>Un istante reale del pancake campione 056, seguito in ogni fase. Ogni immagine e ogni numero sono il dato effettivo di quella fase.</sub>
</div>

1. **Trovare il pancake.** YOLO11s-seg, addestrata su 1.122 fotogrammi della
   nostra cucina (817 con un pancake, 305 senza), localizza il pancake. Il
   rilevatore gira ogni 90 fotogrammi e nel frattempo si riusa l'ultimo
   riquadro valido, con il riquadro precedente e poi un ritaglio centrale come
   ripieghi.
2. **Ritagliarlo.** Un quadrato 256 x 256 attorno al riquadro, con un margine
   del 10%. Da qui in poi il modello vede il pancake, non la cucina.
3. **Guardare indietro di dodici secondi.** Un ritaglio al secondo, gli ultimi
   dodici: il modello ragiona solo sul passato. Ogni ritaglio riceve una
   correzione dell'illuminazione gray-world e la normalizzazione ImageNet.
4. **Cinque teste, una rete.** Una ResNet-18 ImageNet congelata codifica ogni
   ritaglio (512 feature, proiettate a 256). Una TCN causale con tre blocchi
   residui (dilatazioni 1, 2, 4) legge la sequenza e il suo ultimo passo
   alimenta cinque teste: fase (lato 1, flip, lato 2), avanzamento del lato
   corrente, tempo al flip, tempo alla fine e prontezza. Si addestrano solo
   1,32 M dei 12,49 M di parametri, così un training set di 78 pancake non
   viene imparato a memoria.
5. **Avviso.** La prontezza deve restare sopra la soglia (80% di default) per
   un tempo di tenuta (3 s di default) prima che Pancake Live mostri FLIP o
   DONE, così una singola previsione rumorosa non lo fa scattare.

In addestramento ogni istante viene visto due volte, una per camera, e una
**loss di consistenza** penalizza le due viste quando non concordano su fase,
avanzamento, prontezza e tempi. Non c'è nessun ingresso che dica quale camera
si sta guardando, quindi la rete non può imparare una scorciatoia per ogni
punto di vista.

<details>
<summary><b>L'architettura nel dettaglio</b></summary>
<br>
<img src="docs/figures/architecture.png" alt="Architettura CNN+TCN: dodici ritagli, ResNet-18 condivisa e congelata, proiezione lineare, TCN causale con tre blocchi residui dilatati, cinque teste di uscita" width="100%">

La funzione obiettivo è

```
L = L_phase + 1.5 L_progress + 0.7 L_time-to-flip + 0.3 L_time-to-done + 1.5 L_readiness + 0.5 L_consistency
```

con cross-entropy per la fase, Smooth-L1 mascherata per l'avanzamento e per i
due tempi (nello spazio log(1 + s)) e binary cross-entropy per la prontezza.
Durante il flip avanzamento e tempi sono mascherati. L'addestramento usa AdamW
(lr 2e-4, weight decay 1.5e-3), 3 epoche di warm-up e poi decadimento coseno,
batch 48, precisione mista e gradient clipping; il checkpoint si sceglie con un
punteggio di validazione dominato da prontezza e avanzamento (epoca migliore
12, early stop a 27). Siccome il backbone è congelato, le sue feature si
calcolano una volta sola e si tengono in cache.

<img src="docs/figures/lifecycle.png" alt="Il ciclo di cottura: lato 1, flip, lato 2, delimitati da quattro eventi annotati, con campionamento più fitto vicino al flip e al ritiro" width="100%">
</details>

## Risultati

Su un **test split disgiunto per pancake** (16 pancake, 2.604 clip mai viste in
addestramento), confrontati con baseline banali:

| Metrica | Baseline | SPATULA |
| --- | ---: | ---: |
| Accuratezza della fase (più alto è meglio) | 0,492 | **0,930** |
| MAE dell'avanzamento (più basso è meglio) | 0,269 | **0,161** |
| MAE del tempo all'evento, secondi (più basso è meglio) | 21,85 | **17,87** |
| F1 della prontezza (più alto è meglio) | 0,324 | **0,490** |
| F1 della prontezza, soglia calibrata 0,60 | 0,324 | **0,650** |

La segmentazione raggiunge precisione 0,976, recall 1,000, mAP@0.5 della
maschera 0,993 e **mAP@[.5:.95] della maschera 0,947**.

<table>
<tr>
<td width="33%"><img src="docs/figures/phase-confusion.png" alt="Matrice di confusione delle fasi sul test split"></td>
<td width="33%"><img src="docs/figures/progress-scatter.png" alt="Avanzamento previsto contro reale sul test split"></td>
<td width="33%"><img src="docs/figures/readiness-histogram.png" alt="Probabilità di prontezza per i campioni pronti e non pronti del test"></td>
</tr>
<tr>
<td><sub>L'unico errore di fase rilevante: i primi istanti del flip letti come lato 1.</sub></td>
<td><sub>L'avanzamento previsto segue la diagonale, con una leggera spinta verso gli estremi.</sub></td>
<td><sub>La prontezza è bimodale, quindi una soglia calibrata a 0,60 cade nel vuoto fra i due gruppi.</sub></td>
</tr>
</table>

**Come leggere questi numeri.** Fase e avanzamento sono affidabili. La parte
difficile sono i tempi esatti: la durata di cottura varia molto da un pancake
all'altro e, dopo il flip, il lato che sta cuocendo è rivolto verso il basso e
non si vede. I tempi vanno letti come un conto alla rovescia approssimativo,
non come un orologio. Il test split ha 16 pancake, quindi i valori qui sopra
hanno una varianza reale. In una sessione dal vivo, un pancake cotto seguendo
solo gli avvisi di SPATULA è venuto cotto come si deve
([paper](paper/SPATULA_paper.pdf), sezione 5).

Il modello ha imparato da una ricetta, in una cucina, con due padelle. Con un
fornello, una padella, una pastella o una luce molto diversi servono dati
nuovi.

<details>
<summary><b>Curve di addestramento e segmentazione</b></summary>
<br>
<img src="docs/figures/training-curves.png" alt="Curve di addestramento e validazione del modello di cottura" width="100%">
<img src="docs/figures/segmentation-map.png" alt="mAP di validazione di YOLO11s-seg durante l'addestramento" width="60%">
<img src="docs/figures/crop-strip.png" alt="Ritagli YOLO del pancake 56 lungo il ciclo di cottura" width="100%">
</details>

## Dataset

Abbiamo registrato **111 pancake**, ognuno ripreso contemporaneamente da una
camera **dall'alto** e da una **angolata**: **222 video sincronizzati**,
1080 x 1080 a 30 fps, circa 56 GB. Ogni pancake è annotato con quattro eventi
del ciclo (inizio cottura, inizio flip, fine flip, ritiro) e un'etichetta di
qualità, e lo split è per pancake (78 / 17 / 16), così nessun pancake compare
in due split.

<div align="center">
<img src="docs/dataset-samples.jpg" alt="I tre pancake campione, vista dall'alto e angolata, in quattro momenti della cottura" width="760">
</div>

**Tre di questi pancake sono nel repository**, in entrambe le viste, con le
annotazioni: [`dataset/samples/`](dataset/samples/). Sono ricodifiche
720 x 720 che conservano ogni fotogramma degli originali, quindi i numeri di
fotogramma annotati valgono così come sono.

> [!IMPORTANT]
> **Il dataset completo di 111 pancake è disponibile su richiesta.**
> Scriveteci con una
> [richiesta di accesso al dataset](https://github.com/spatula-ai/spatula/issues/new?template=dataset_request.yml)
> o agli indirizzi e-mail sulla prima pagina del
> [paper](paper/SPATULA_paper.pdf), dicendoci chi siete e per cosa vorreste
> usarlo.

Formato, colonne delle annotazioni e modalità di registrazione sono descritti
in [`dataset/README.md`](dataset/README.md).

## Pancake Live

<table>
<tr>
<td width="50%"><img src="docs/screenshot-cooking.png" alt="Pancake Live durante il lato 1, camera angolata: prontezza 43 per cento, riquadro attorno al pancake"></td>
<td width="50%"><img src="docs/screenshot-flip.png" alt="Pancake Live mostra l'avviso FLIP"></td>
</tr>
<tr>
<td><img src="docs/screenshot-side2.png" alt="Pancake Live durante il lato 2, prontezza 24 per cento"></td>
<td><img src="docs/screenshot-done.png" alt="Pancake Live mostra l'avviso DONE"></td>
</tr>
</table>
<sub>La finestra dell'app, disegnata fuori schermo su fotogrammi del pancake campione 056 con i valori che il modello ha prodotto in quei secondi (<a href="tools/make_screenshots.py"><code>tools/make_screenshots.py</code></a>). In alto a sinistra la camera angolata.</sub>

Pancake Live è un'app desktop per Windows 10 e 11. Punta una webcam sulla
padella e lei mostra il lato corrente, un anello di prontezza, una barra di
tenuta e, quando è il momento, **FLIP** o **DONE** a tutto schermo.
L'interfaccia è in inglese. Entrambi i modelli addestrati sono inclusi.

**Avviarla**

1. Installa [Python](https://www.python.org/downloads/) dalla 3.10 alla 3.13,
   spuntando *Add python.exe to PATH*.
2. Scarica `Pancake-Live-<versione>-windows.zip` dall'[ultima release](https://github.com/spatula-ai/spatula/releases/latest)
   ed estrailo (oppure clona il repository e apri la cartella `app`). Lo zip
   contiene anche i tre video campione, in `samples\`.
3. Doppio clic su `setup.bat`, una volta sola. Crea un ambiente privato in
   `app\.venv` e installa PyTorch, Ultralytics, OpenCV e PySide6, circa 3 GB.
4. Doppio clic su `run_pancake_live.bat`, inquadra la padella e tocca lo
   schermo.

Se c'è una GPU NVIDIA viene usata (qualsiasi scheda dalla serie GTX 10 alla
RTX 50); altrimenti l'app gira sulla CPU. Niente fornello a portata di mano?
Apri il menu, scegli **Load offline video** e prendi uno dei video campione
(`samples\` nello zip, `dataset\samples\` nel repository): viene riprodotto a
velocità reale, come se fosse dal vivo.

Altro in [`app/README.md`](app/README.md) (in inglese): comandi,
impostazioni, registrazioni e come viene presa la decisione.

## Addestramento

La pipeline in [`training/`](training/) è quella descritta nel paper, in tre
script:

```bash
pip install -r training/requirements.txt   # prima installa torch/torchvision per la tua CPU o GPU
python training/1_train_segmentation.py --data-in seg_data      # YOLO11s-seg su poligoni in formato YOLO
python training/2_build_crop_dataset.py                          # ritagli e campioni temporali dai video
python training/3_train_cooking.py                               # CNN+TCN con la loss di consistenza
```

L'addestramento richiede il dataset completo. I pesi distribuiti con Pancake
Live si caricano nel modello di questo codice senza modifiche. Dettagli,
ingressi e uscite: [`training/README.md`](training/README.md).

## Rigenerare le immagini

Ogni immagine di questo README è generata dai file del repository:

```bash
python tools/make_readme_assets.py                       # griglia del dataset e timelapse
python tools/make_paper_preview.py                       # le sei pagine del paper
python tools/replay_video.py dataset/samples/top/top_056.mp4 build/replay_top_056.csv
python tools/replay_video.py dataset/samples/angled/angled_056.mp4 build/replay_angled_056.csv
python tools/make_screenshots.py build/replay_top_056.csv build/replay_angled_056.csv
python tools/make_hero.py build/replay_top_056.csv build/replay_angled_056.csv
python tools/make_pipeline_figure.py build/replay_top_056.csv
```

`replay_video.py` esegue il ciclo di decisione di Pancake Live su un video,
seguendo il tempo del video invece dell'orologio, così curve e schermate
mostrano ciò che l'app avrebbe mostrato. Le figure in `docs/figures/` sono
quelle del paper.

## Citare

Se usi SPATULA, i suoi modelli o i suoi dati, cita il paper. Il pulsante *Cite
this repository* di GitHub fornisce il riferimento da
[`CITATION.cff`](CITATION.cff).

```bibtex
@techreport{carattoli2026spatula,
  title       = {{SPATULA}: Segmentation-based Pancake Assessment using Temporal Understanding and Lifecycle Analytics},
  author      = {Carattoli, Federico and Cattaneo, Alessandro},
  institution = {Sapienza University of Rome, Department of Computer Science},
  year        = {2026},
  note        = {AI-LAB course project, Bachelor's Degree in Applied Computer Science and Artificial Intelligence},
  url         = {https://github.com/spatula-ai/spatula}
}
```

## Licenza

Apache License 2.0, vedi [`LICENSE`](LICENSE). Puoi usare, modificare e
ridistribuire codice, modelli e campioni, anche a fini commerciali, purché
conservi la nota di copyright e il file [`NOTICE`](NOTICE) e dichiari cosa hai
cambiato. In parole semplici: **usalo liberamente e cita SPATULA e i suoi
autori.**

I pesi della segmentazione sono stati addestrati con Ultralytics YOLO, che ha
licenza AGPL-3.0: verifica i suoi termini prima di usarli in un prodotto. La
presentazione usa il modello del corso della Sapienza Università di Roma, il
cui nome e logo non sono coperti da questa licenza. Dettagli in
[`NOTICE`](NOTICE).

## Autori

- **Federico Carattoli** ([@rlpb](https://github.com/rlpb))
- **Alessandro Cattaneo** ([@aleCatt](https://github.com/aleCatt))

Realizzato con PyTorch, Ultralytics YOLO, OpenCV, Albumentations e PySide6.
Domande e idee sono benvenute nelle
[issue](https://github.com/spatula-ai/spatula/issues); vedi
[`CONTRIBUTING.md`](CONTRIBUTING.md) e [`SECURITY.md`](SECURITY.md).
