# DNL – check.md (memoria di continuità)

Aggiornato al 19 dicembre 2026 (`motore_qwen4.py v5.1` + `dnl_studio.py v6.2`: **`Qwen4-35B-A3B-int4` `30,87 GB`** misurato in Opera Mobile con Vision reale a **`~2,04 tok/s` (`0,49 s/tok`, `40/40 RAM + lm_pin + io=12`)** e su Termux `--check` a `tot=623ms`; base **INT8 `54,41 GB`** fino a `619 ms/tok (~1,62 tok/s)` CLI / `~1,03 tok/s` Opera; v5.1 aggiunge **Hot-Expert Reservoir** + kernel Q4 4-righe `dot_q4_sdot_r4` + `gdn_step_mt` pronti per test su Termux). In una nuova chat allega questo file, `README.md` e i programmi `.py` che vuoi modificare: la nuova chat non vede il codice se non lo alleghi.

## Punto di partenza: la biblioteca

Il modello è una biblioteca enorme. Non entrano migliaia di persone insieme: ne entrano 4 alla volta, cercano i libri che servono ed escono. Appena una finisce, ne entra un'altra. Sono i **4 slot**.

Nel modello attuale i "libri" (strati) si consultano in ordine: uno slot calcola, gli altri portano in RAM i successivi. Questo evita che il modello troppo pesante blocchi il telefono cercando di caricare tutto insieme, tenendo occupata solo la memoria di 4 lavori alla volta.

La **diffusione** serve a scrivere più parole con un solo passaggio, senza fare la coda una parola alla volta: invece di generare e aspettare un token dopo l'altro, un singolo giro sui pesi produce più token insieme.

## Obiettivo

Usare su un telefono modelli che di base sono troppo pesanti per avviarsi, con i pesi originali. Cavia: **POCO F6 Pro** (11,7 GB di RAM, processore con `bf16` e `i8mm`). Traguardo futuro: modelli molto più grandi, fino a circa 550 miliardi di parametri.

## Modello di prova

`yuchen-zhu-zyc/HybridDiffusion-4B` (deriva da Qwen3.5-4B, architettura `Qwen3_5DLLMForConditionalGeneration`, licenza non commerciale).

- 9,68 GB, 2 file, 427 tensori, 4.841.450.496 parametri, tutto BF16, solo testo (`vocab_size: 248320`, `hidden_size: 2560`, `intermediate_size: 9216`).
- 32 strati: 24 lineari (Gated DeltaNet) e 8 di attenzione (uno ogni quattro). Non è un MoE.
- Stessi pesi per modo tradizionale e diffusione (AR-Trust e Diffusion-Trust). Token maschera nativo `MASK_ID = 248077`.
- Scartati per ora: Qwen4-35B-A3B (114 GB) e DeepSeek-V4.1-Flash-1017 (non sta nel telefono).

## La conversione BF16

I pesi sono in BF16 (2 byte per numero). NumPy calcola in float32 (4 byte). La conversione sposta i 16 bit nella metà alta di un numero a 32 bit: **i valori restano identici**, ma costa tempo e memoria.

## Risultati misurati

| Prova | Risultato |
| --- | --- |
| Lettura, file di prova | 1 slot 2,48 GB/s; 4 slot 2,94 GB/s |
| Motore di prova, 1 parola | 1 slot 5,7 s; 4 slot 3,3 s |
| Motore di prova, 4 parole | 1 slot 8,8 s; 4 slot 5,6 s |
| Prima parola vera (v1 NumPy) | "La capitale d'Italia è" → " Roma" (36%), 6,7–7,0 s |
| Frase di 8 token (v1 NumPy) | "Roma, che si trova nel centro Italia", 3,4–3,9 s a token |
| Domanda in chat (v1 NumPy) | "quanto fa 100 x 289" → 28.900 (giusto), 80 token in 314 s |
| Risposta breve (v1 NumPy) | "quanto fa 100 x 289? Rispondi solo con il risultato" → 28.900, 6 token in 35 s |
| Quanti slot (1 parola) | 2: 4,2 s · 3: 3,5 s · **4: 3,3 s** · 6: 3,4 s · 8: 3,5 s |
| Calcoli di uno strato, 1 parola (stima per passaggio) | NumPy 2,07 s · C++ esatto 0,29 s |
| Calcoli di uno strato, 4 parole (stima per passaggio) | NumPy 9,51 s · C++ esatto 0,45 s · C++ BFDOT 0,27 s |
| **motore_v2.py (0 strati fissi)** | "Roma, che si trova nel centro Italia" (identica): 1° token **3,6 s**, poi **2,9–3,0 s/token** |
| **motore_v2.py (--fissi 1.5 → 6 strati, 1,34 GB)** | Frase e % identiche: 1° token **2,8 s**, poi **2,1–3,1 s/token** (tipico 2,2–2,8 s) |
| **motore_v2.py (--fissi 3.0 → 13 strati, 2,90 GB)** | Frase e % identiche (" Roma, che si trova nel"): **2,8 s / 2,0 s / 2,5 s / 3,1 s** |
| **diffusione.py (AR-Trust, --fissi 3.0 → 12 strati, testo libero)** | "Roma, che si trova nel centro Italia" (identica): 8 token in **23,1 s** (8 passaggi, **2,89 s/token**, +2 token/ciclo) |
| **diffusione.py (Diffusion-Trust, --fissi 3.0, soglia 0,95, testo libero)** | "Roma, che si trova nel regione centrale" (degradata): 8 token in **22,6 s** (8 passaggi, **2,82 s/token**, 3 passi + conferma/blocco) |
| **diffusione.py (AR-Trust, --fissi 3.0 → 13 strati, formato chat)** | "100 x 289? Rispondi solo con il risultato" (33 token prompt) → **'28900'**, 5 token visibili (+ fine) in **11,8 s** (4 passaggi, **2,36 s/token** visibile · ciclo 1: +3 `'289'`, ciclo 2: +2 `'00'` + fine; escluso tempo lettura prompt) |
| **diffusione.py (Diffusion-Trust, --fissi 3.0 → 13 strati, soglia 0,95, chat)** | "100 x 289? Rispondi solo con il risultato" → **'28900'**, 5 token visibili in **16,2 s** (6 passaggi, **3,23 s/token** · 1° blocco +4 token `'2890'` in 3 passaggi = **6,8 s**; 2° blocco sprecati 2 passaggi dopo `<|im_end|>`) |
| **diffusione.py (AR-Trust, --fissi 3.0 → 13 strati, lista 18 token)** | "Elenca i primi 6 numeri primi separati da virgola" (28 token prompt) → **'2, 3, 5, 7, 11, 13'**, 18 token in **33,0 s** (12 passaggi, **1,83 s/token** · cicli 2–5 tutti **+4 token/ciclo** a ~1,35 s/token) |
| **laboratorio.py crono (10 fissi = 2,24 GB)** | Bozza T=4: **2,43 s** (**calcolo 1,46 s** [fissi 0,47 + strati 0,88 + vocab 0,11] vs attesa disco **0,97 s** [strati 0,72 + vocab 0,25], foto 0,00 s) · Verifica T=4: **2,62 s** (**calcolo 1,81 s** incl. copie `S` vs attesa **0,78 s**) · Lista 18 token: **37,4 s** (2,08 s/token, telefono più caldo e 10 fissi) |
| **laboratorio.py filone-b (B1: DeltaNet senza scrittura MASK)** | Italiano libero: **23,6 s** (2,96 s/token, +2/ciclo) · Numeri primi: **49,1 s** (16 passaggi, **2,73 s/token** — **peggiorato**, ripete cifre come `'222,'`, `'55,,'`) |
| **laboratorio.py filone-b (B2: bozza leggera, -7 strati lineari)** | Italiano libero: **28,5 s** (10 passaggi, 3,56 s/token — peggiorato) · Numeri primi: **34,0 s** (12 passaggi, **1,89 s/token**, bozza scesa a ~2,49 s contro ~3,08 s verifica nello stesso test) |
| **chiedi_v2.py (chat AR-Trust, --fissi 3.0 → 13 strati, 220 token)** | Richiesta Python `valida_parentesi`: **220 token in 419,5 s** (130 passaggi, **1,91 s/token** costante per 7 minuti, ~3,38 token/ciclo) |
| **motore_int8.py (INT8 separato 4,85 GB, 30/40 blocchi = 3,35 GB in RAM)** | Conversione 427/427 in 74,2 s · **AR 4 token**: `' Roma, che si'` (1° `Roma 37,9%`) in **1,35 s** (**0,34 s/token**, ~8× più veloce di BF16) |
| **motore_int8.py (INT8 AR-Trust, lista + Python)** | **Numeri primi**: `'2, 3, 5, 7, 11, 13'` (**18 token in 8,29 s**, 12 passaggi, **0,46 s/token**, 4× vs BF16 33,0 s) · **Python `valida_parentesi` + 3 assert**: **90 token in 35,48 s** (48 passaggi, **0,39 s/token**) |
| **motore_int8.py (INT8 SDOT, 13/40 RAM = 1,45 GB con poca RAM libera)** | **AR**: **0,88 s/tok** (disco freddo) → **Primi**: **0,53 s/tok** (`9,58 s`) → **Python 90 tok**: **0,40 s/tok** (`36,39 s`): conferma che con 27/40 blocchi fuori RAM comanda la banda disco (`2,94 GB/s`) |
| **motore_int4.py (INT4 FP32 2,72 GB, 40/40 blocchi = 2,37 GB in RAM)** | Conversione 427/427 in 96,1 s · **AR 4 token**: `' Roma, una delle'` (1° `Roma 27,4%`) in **1,30 s** (**0,32 s/tok**) · **Primi**: 24 tok in 8,30 s (**0,35 s/tok**) · **Python**: 90 tok in 33,31 s (**0,37 s/tok**, `valida_parentesi` + 3 assert validi) |
| **motore_int4.py (INT4 SDOT `vdotq_s32`, 5 fili, 25/40 RAM = 1,57 GB)** | **AR 4 token**: `' Roma, una delle'` (1° `Roma 28,3%`) in **0,84 s** (**0,21 s/tok**) · **Primi**: 24 tok in **4,89 s** (**0,20 s/tok = 5 tok/s!**) · **Python `valida_parentesi` + 3 assert**: 90 tok in **19,46 s** (**0,22 s/tok**) |
| **motore_int4.py (--esperimento 18/40 RAM: FP32 vs SDOT `vdotq_s32`)** | **FP32 (4 fili)**: **0,492 s/tok** (Lineari **523 ms** = 88%) · **SDOT 2 fili**: **0,283 s/tok** · **SDOT 4 fili**: **0,237 s/tok** · **SDOT 5 fili**: **0,228 s/tok (~4,4 tok/s**, Lineari **154 ms**, >2,1× vs FP32!) · **SDOT 6 fili**: 0,242 s/tok · **Slot 0/40**: 0,378 s/tok · risposta identica `' Roma, una delle'` |
| **motore_int4.py (--test-slot: cold vs warm vs RAM, SDOT 5 fili)** | **0/40 freddo (4 slot)**: **0,480 s/tok** (Lineari 213 ms, AttesaSlot 101 ms) · **0/40 caldo PageCache**: **0,311 s/tok** (AttesaSlot 32 ms) · **2 slot freddo**: **0,432 s/tok** · **6 slot freddo**: **0,317 s/tok** · **19/40 metà RAM (1,20 GB)**: **0,239 s/tok** (AttesaSlot **13 ms**) · **40/40 in RAM (2,37 GB)**: **0,155 s/tok (~6,5 tok/s**, AttesaSlot **0 ms**) |
| **motore_int8.py (--test-slot: cold vs warm vs RAM, SDOT 5 fili)** | **0/40 freddo (4 slot)**: **1,029 s/tok** (AttesaSlot **701 ms**) · **0/40 caldo PageCache**: **0,596 s/tok** (AttesaSlot 208 ms) · **2 slot freddo**: **0,657 s/tok** · **6 slot freddo**: **0,629 s/tok** · **14/40 metà RAM (1,57 GB)**: **0,360 s/tok** (AttesaSlot **77 ms**) · **27/40 max RAM (3,02 GB)**: **0,282 s/tok (~3,5 tok/s**, AttesaSlot **62 ms**) |
| **dnl_studio.py v1..v4 (costruttore stile AI Studio su INT8/INT4)** | **Gioco Tris HTML completo**: funzionante sul POCO F6 Pro in **1.179 token** in `~/dnl/progetti` · **v4**: lettura selettiva (mappa + `<leggi>`/`<cerca>`) + cache KV del prompt di sistema |

- A ogni token si leggono 8,41 GB (con 0 strati fissi).
- 4 thread vanno meglio di 8. C++ esatto differisce da NumPy solo dello 0,0001%; BFDOT dello 0,25% sui numeri singoli (ancora da verificare sulle risposte complete).
- Con `motore_v2.py` (0 fissi), i calcoli spariscono dietro la lettura UFS 4.0: 2,9–3,0 s/token combaciano con il limite di sola lettura (~2,9 s).
- Con `--fissi 1.5` (6 strati, 1,34 GB) e `--fissi 3.0` (13 strati, 2,90 GB) il minimo scende a **2,0 s/token**, con oscillazioni fino a 3,1 s per attività di sistema/calore.
- Costo RAM per slot: ~0,23 GB ciascuno (2 slot = 0,5 GB · 4 slot = 0,9 GB · 8 slot = 1,8 GB). Salire oltre 4 slot (es. 2 gruppi da 4 = 8 slot) non velocizza perché il limite è la banda di lettura del disco (~2,94 GB/s) e gli strati vanno in ordine; per la diffusione bastano gli stessi 4 slot, calcolando le 4 parole insieme sullo stesso strato già letto.
- Limitatore RAM già presente in `motore_v2.py`: lascia sempre almeno 1,8 GB liberi da `/proc/meminfo`.
- **Scoperta chiave da `laboratorio.py` (14 dic 2026)**:
  1. **Il collo di bottiglia principale attuale è il calcolo CPU/Python (`1,46–1,81 s`), NON più l'attesa del disco (`0,78–0,97 s`)**: con 10 strati fissi, oltre il 60% del tempo va in calcolo (`fissi` 0,47–0,50 s + calcolo strati 0,88–1,18 s + vocab 0,11–0,13 s). Le cause principali sono: i 24 strati `Gated DeltaNet` girano ancora in Python/NumPy a 1 thread, `lineare()` usa FP32 invece di `BFDOT` hardware, e `Verifica T=4` copia `S` (`~0,30 s` extra). Pool thread C++ e file aperti da soli hanno inciso pochissimo.
  2. **B1 refutato**: senza aggiornamento sequenziale di `S` sui `[MASK]`, DeltaNet non distingue gli slot e ripete lo stesso token (`'222'`, `'55'`, `'77'`).
  3. **B2 (salto 7 strati nella bozza)**: funziona su risposte strutturate/prevedibili (risparmia ~0,59 s a bozza mantenendo 12 passaggi), ma peggiora su italiano libero (28,5 s vs 23,1 s).

## File sul telefono

Programmi `.py` in `~/storage/downloads`, modello e tokenizer in `~/dnl/HybridDiffusion-4B/modello`, rapporti e nucleo C++ compilato in `~/dnl`.

| File | A cosa serve |
| --- | --- |
| `leggi_intestazioni.py` | legge l'elenco dei tensori senza scaricare i pesi |
| `prova_velocita.py` | velocità di lettura, 1 e 4 slot |
| `prova_calcoli.py` | tempo dei calcoli con NumPy |
| `motore_slot.py` | legge e moltiplica i pesi veri, misura i tempi |
| `tokenizzatore.py` | testo ↔ numeri |
| `motore_parole.py` | motore con i calcoli veri (da transformers v5.17.0) |
| `chiedi.py` | domande e risposte (massimo 80 token) |
| `prova_cpp.py` | NumPy contro C++ (eseguito) |
| `prova_slot.py` | 2, 3, 4, 6, 8 slot (eseguito) |
| `motore_v2.py` | **eseguito e verificato**: C++ esatto + strati fissi in RAM |
| `diffusione.py` | **eseguito e verificato**: AR-Trust fino a **1,83 s/token** (+4 token/ciclo su liste/calcoli) |
| `laboratorio.py` | **eseguito**: svelato che calcolo CPU/Python pesa **1,46–1,81 s** (contro 0,78–0,97 s di attesa disco) |
| `prova_turbo.py` | **corretto (3ª vers.)**: DeltaNet C++ Esatto (tolto `/sqrt(dk)` errato su `k`; 1 token = **2,36 s** con 12 fissi) |
| `chiedi_v2.py` | **eseguito e verificato**: chat veloce `motore_v2 + AR-Trust` (220 token a **1,91 s/token**) |
| `studia_modelli.py` | **eseguito e verificato**: certificato `4B` BF16 puro, **237,4 GB liberi**, mappato `Qwen4-35B-A3B` da remoto |
| `motore_int8.py` | **eseguito (SDOT `vdotq_s32` + `--test-slot`)**: da **1,029 s/tok** (0/40 freddo) a **0,360 s/tok** (14/40 metà RAM) fino a **0,282 s/tok** (27/40 RAM) |
| `motore_int4.py` | **eseguito (SDOT + `--test-slot`)**: **0,480 s/tok** (0/40 freddo) · **0,239 s/tok** (19/40 RAM, 13 ms attesa) · **0,155 s/tok** (40/40 RAM, **6,5 tok/s**) |
| `dnl_studio.py` | **v6.2 (aggiornato)**: layout mobile compatto, lettura reale `App RSS + RAM libera`, KV Cache + compattazione, auto-preset veloce INT8/INT4, Video Wan 2.2, bottoni separati Elimina file/cartella |
| `quantizza_qwen4_int8.py` | **eseguito e verificato**: `105,84 GB -> 54,41 GB` in `13m 19s` (`544/544` OK, `213 MB` RAM) |
| `quantizza_qwen4_int4.py` | **eseguito e verificato**: `105,84 GB -> 30,87 GB (3,43×)` in `18m 45s` (`544 Q4 + 922 org`, `265 MB` RAM, `VERIFICA OK`) |

Comandi rapidi Termux: `python ~/dnl/motore_qwen4.py -m ~/dnl/Qwen4-35B-A3B-int4 --check`, `python ~/dnl/motore_qwen4.py -m ~/dnl/Qwen4-35B-A3B-int8 --check`, `cd ~/storage/downloads && python dnl_studio.py` (apri `http://127.0.0.1:8080`).

## Resoconto: modello originale BF16 vs stima se fosse quantizzato

- **Certificato bit per bit su `HybridDiffusion-4B` (`studia_modelli.py`, MISURATO):**
  1. `config.json`: nessuna `quantization_config`, `torch_dtype = bfloat16`.
  2. `427/427` tensori tutti `BF16`, `4.841.450.496` parametri × `2,00 byte` = **9,68 GB esatti**.
  3. Campione reale (`layers.0.linear_attn.in_proj_a.weight`): **236** valori distinti su 256 pesi (`1.383` su 4.096), **128/128 mantisse 7-bit** e **15 esponenti**. **Verdetto: BF16 originale al 100% (nessuna quantizzazione nascosta).**
- **Matematica esatta anche nel C++**: `motore_v2.py`, `diffusione.py` e `chiedi_v2.py` convertono i numeri BF16 in `float32` senza approssimazioni (`0,0001%` vs NumPy) e `AR-Trust` verifica ogni token in modo causale senza cambiare le risposte.
- **Confronto BF16 originale vs INT8 vs INT4 sullo stesso POCO F6 Pro (MISURATO):**
  - **BF16 originale (9,68 GB)**: max ~13/32 strati in RAM = 2,90 GB; restano oltre 5,5 GB da disco per ogni giro → **2,0–3,0 s/passaggio** (**1,83–1,91 s/token** con `AR-Trust`).
  - **INT8 separato (4,85 GB)**: con 30/40 blocchi in RAM `0,34 s/tok` (AR) e `0,39–0,46 s/tok` (AR-Trust); con poca RAM libera (`13/40 = 1,45 GB`) scende a **0,40–0,88 s/token** perché ritorna limitato dal disco.
  - **INT4 separato + SDOT (2,72 GB)**: entra in 1,6–2,4 GB RAM e con `vdotq_s32` a **5 thread** raggiunge **0,20–0,22 s/token (~5 token/s)** scrivendo 90 righe Python valide in **19,46 s**.

## Studio ed Esperimenti reali su `Qwen/Qwen4-35B-A3B` (17 dic 2026, BF16 puro)

- **Download completato e verificato (`~/dnl/Qwen4-35B-A3B`, MISURATO)**:
  - **113,65 GB**, **51 file**, **33 shard Safetensors**, **1.466 tensori**, **0 incompleti**. Spazio libero rimasto su telefono: **107 GB** su 464 GB (`clang` e `gcc` presenti).
  - **Suddivisione reale dei pesi letta dagli shard**:
    - `experts`: **64,42 GB** (40 layer × 256 esperti, **8 attivi/token = 50,33 MB/strato** contigui `6,29 MB` cad.).
    - `ple_ngram`: **41,00 GB** (`layers.1.ple.ple_embedding.ngram_embedding.shard_0..127` `[1250028, 128]` BF16 + 3 indici `I64`).
    - `altri_text`: **5,61 GB** (`embed_tokens` **1.017,12 MB**, `lm_head` **1.017,12 MB**, **~3,57 GB** fissi dei 40 layer: 30 `Gated DeltaNet` + 10 `Full Attention` con `Indexer` + `Hyper-Connections` a 4 flussi `8192`).
    - `mtp`: **1,72 GB** (**106,6 MB** fissi + **1.610,6 MB** esperti).
    - `vision`: **0,89 GB** (**333 tensori**, **893,1 MB**).
  - **Tokenizer**: `tiktoken.model` (**4,83 MB** base64 puro) + `encoding_qwen4.py` (`Qwen4ChatEncoder`) + `tokenization_qwen4.py` + `tokenizer_config.json` (33 token aggiunti; nessun `tokenizer.json`, `tiktoken` non installato).
- **Prove Slot BF16 puro su POCO F6 Pro (MISURATE, zero quantizzazione)**:

| Prova Qwen4 BF16 | Risultato misurato |
| --- | --- |
| **`test_slot_qwen4.py` Tok1 (Python 1T, NORMALE)** | `2.013 MB` letti in **2.622 ms** (**0,77 GB/s** · picco L16 `130,9 ms` · RSS `206,4 MB` · MemAvail `4.048 MB`) |
| **`test_slot_qwen4.py` Tok2 (Python 1T, `DONTNEED`)** | `2.013 MB` letti in **2.422 ms** (**0,83 GB/s** · picco L24 `65,7 ms` · RSS `206,3 MB` · MemAvail `4.071 MB`, HWM `216,3 MB`) |
| **`test_slot_qwen4.py` Lookup `PLE + Embed`** | **8.192 B** da 128 shard + embed in **5,30 ms** (RAM ferma a **206,3 MB**, zero caricamento dei 41 GB) |
| **`test_slot_c.py` C IO 1 thread (`4 slot = 201,3 MB`)** | `2.013 MB` in **1.829 ms** (**1,10 GB/s** · RSS `195,1 MB`) |
| **`test_slot_c.py` C IO 2 thread** | `2.013 MB` in **1.063 ms** (**1,89 GB/s**) |
| **`test_slot_c.py` C IO 4 thread** | `2.013 MB` in **785 ms** (**2,56 GB/s** · >3× vs Python) |
| **`test_slot_c.py` C OVERLAP (4T IO + CPU BF16)** | **797 ms** (**1,25 tok/s** teorici per i soli esperti · calcolo nascosto al 98%, solo `+12 ms` rispetto all'IO) |
| **`test_slot_c.py` C `lm_head` slot-stream** | `1.017 MB` a fette in `slots[0]` in **680 ms** (**1,50 GB/s** · RSS fisso a `195,2 MB`) |
| **`test_slot_ibrido.py` (`0/40` RAM, 4 slot unificati = `894 MB`)** | Disco `6.720 MB` · Strati `2.613 ms` + `lm_head` `754 ms` = **3,37 s/token** reali (calcoli 5T inclusi · RSS `856 MB`, Avail `3.518 MB`) |
| **`test_slot_ibrido.py` (`20/40` metà RAM, 4 slot = `894 MB`)** | Disco `4.813 MB` · Strati `1.787 ms` + `lm_head` `855 ms` = **2,64 s/token** reali (calcoli 5T inclusi · RSS `2.674 MB`, Avail `2.343 MB`) |
| **`test_sweep_qwen4.py` Sweep `0→40/40` RAM (slot `894 MB`)** | `0/40`: **3,06 s/tok** (RSS 856 MB) · `10/40`: **2,74 s/tok** (1.829 MB) · `20/40`: **2,46 s/tok** (2.674 MB) · `30/40`: **2,34 s/tok** (3.529 MB) · **`40/40`: 1,94 s/tok** (`1.170 ms` strati + `769 ms lm_head`, RSS `4.163 MB`, Avail `1.369 MB`) |
| **`tokenizzatore_qwen4.py` (puro Python BPE + chat)** | **Verificato su POCO F6 Pro**: `tiktoken.model` caricato in **388 ms** (`248.044` base + `276` speciali = **`248.320`**), frasi + numeri a cifra singola + `encode_chat` `EncodeSegment→int` tutti OK |

- **Architettura esatta letta da `config.json` (`Qwen4MoeForConditionalGeneration`)**:
  - **40 strati** (`hidden_size: 2048`, 3× `linear_attention` + 1× `full_attention` ripetuto 10 volte, `mtp_num_hidden_layers: 1`).
  - **Hyper-Connections**: `hc_count: 4`, `hc_lowrank: 256` (`offset_rmsnorm` `(1 + w)`, 4 corsie parallele = `8192`).
  - **PLE (N-gram 41 GB)**: `ple_layer_ids: [2]`, `ple_embed_dim: 2048`, `ple_conv_kernel_size: 4`, `heads_per_ngram: 8` (`16` teste su numeri primi da `10.000.019`).
  - **QSA Indexer (attenzione sparsa)**: `indexer_budget: 2048`, `indexer_compress_ratio: 4`, `indexer_n_heads: 4`, `indexer_kv_heads: 1`, `indexer_head_dim: 128`.
  - **RoPE**: `mrope_interleaved: True`, `mrope_section: [11, 11, 10]`, `partial_rotary_factor: 0.25`, `rope_theta: 10000000`.

- **Scoperte critiche su Qwen4 BF16 puro (senza quantizzare)**:
  1. **Tutti e 40/40 gli strati fissi entrano in RAM in BF16 puro (`1,94 s/tok`)**: con `40/40` in RAM restano ancora **`1.369 MB` liberi**, scendendo a **`1.170 ms`** per i 40 strati + `769 ms` per `lm_head` (**più veloce di `HybridDiffusion-4B` in BF16**!).
  2. **Spreco di `693 MB` negli slot quando i fissi sono in RAM**: negli slot erano allocati `4 × 223 MB = 894 MB` (dimensionati sul caso peggiore di un singolo strato da 173 MB fissi + 50 MB esperti, dove per errore `mtp.layers.0` era finito dentro `layers.0`). Escludendo `mtp.` e tenendo i fissi in RAM, negli slot passano **solo gli esperti (`50,3 MB/slot` -> `201 MB` totali)**, risparmiando **~693 MB di RAM**!
  3. **Vision (893 MB) e MTP (107 MB fissi + slot)**: entrambi testabili senza problemi in BF16 — Vision caricata solo su immagine e poi liberata, MTP sugli stessi 4 slot.

### Regole d'oro verificate sul POCO F6 Pro
1. **CPU a 5 thread (`FILI = 5`) + pool anti-deadlock**: su Snapdragon 8 Gen 2 ci sono **5 core veloci** (`1× X3 + 2× A715 + 2× A710`); `6` thread rallenta toccando gli `A510`. Nel pool C++ `Piscina` usare sempre `max_k = extra` così cambiare `fili` (`1..8`) non si blocca mai.
2. **Banda UFS 4.0 a 4 slot e `POSIX_FADV_DONTNEED`**: in Python `0,83 GB/s`, in **C 4 thread `2,56 GB/s`**; `DONTNEED` dimezza i picchi di latenza (`130,9 → 65,7 ms`) e mantiene stabile `MemAvailable` (`~4,07 GB`).
3. **Niente quantizzazione automatica**: si procede su **BF16 originale** lasciando margine sicuro di RAM libera sul telefono; eventuali confronti quantizzati saranno decisi dall'utente in seguito.
4. **Workspace `dnl_studio.py`**: memoria su disco, azzeramento KV a fine turno (`motore.azzera()`) e modifiche mirate.

## `motore_qwen4.py` BF16 puro verificato su POCO F6 Pro (18 dic 2026)

- **Architettura reale confermata e implementata in C + Python (zero quantizzazione)**:
  - **Hyper-Connections (4 flussi `8192`)**: inizializzazione simmetrica `tile` sui 4 flussi, `RMSNorm` con `offset=1.0`, `input_mix * 0.25 -> sigmoid`, `block_inject = 2 * sigmoid(... * 0.25)`.
  - **30 strati Gated DeltaNet (`linear_attn`)**: `output_gate_type = "sigmoid"` (scoperta decisiva: con `sigmoid(z)` al posto di `silu(z)`, `"La capitale d'Italia è"` è salito al **98,6% `' Roma'`**), `norm.weight` con `offset=0.0`, kernel C a 5 thread + `causal_conv_silu`.
  - **10 strati Full Attention (`[3,7,11,...,39]`)**: `q_proj` interlacciato `[16, 256+256]` con `sigmoid(gate)`, `q_norm`/`k_norm` (`offset=1.0`), RoPE parziale 25% (`rotate_half` sui primi 64 dim).
  - **MoE 256 esperti (top 8 + shared)**: kernel C `bf16_moe_experts` con errore `2,26e-06` vs NumPy; `lm_head` a fette in doppio buffer su slot 0/1 con errore `9,54e-07`.
  - **PLE (`layers.1.ple`, 41 GB su disco)**: hash n-gram su 16 teste (`8192`) + `dilated_causal_conv_silu` (dilatazione ×3) in `4 KB` di lettura per token.
  - **Chat template (`safe_encode_chat`)**: apre automaticamente `<|im_start|>assistant\n` e chiude `<think>\n</think>\n\n` per risposte dirette (opzione `--think` per vedere il ragionamento).

| Verifica `motore_qwen4.py` BF16 puro | Risultato misurato su POCO F6 Pro |
| --- | --- |
| **Avvio & Slot (`--min-liberi 1800`)** | **`Pin=15/40`** (con 3,17 GB liberi) · `Gate=sigmoid` · `Slot=4×224 MB` · `Boot=2,73 s` · `Avail 3.167 → 3.335 MB` (stabile con `DONTNEED`) |
| **Chat v2 Batch Prefill (`"Qual è la capitale d'Italia?"`, 33 tok)** | **Prefill: `12,74 s` (`2,59 tok/s`, 6,15× vs `78,37 s`!)** · **Decode: 16 tok in `38,94 s` (`2,60 s/tok` su 15 gen)** · `"La capitale d'Italia è **Roma**."` |
| **Testo diretto (`"La capitale d'Italia è"`, 6 tok)** | **noPLE**: **`' Roma'` (98,6%, 1°)** in `14,4 s` prefill · **PLE**: **`' Roma'` (98,1%)** / frase fluente a **2,58 s/tok** anche con `Pin=0/40` |
| **Chat diretta (`"Quanto fa 2+2?..."`, `--chat`)** | **noPLE**: **`'4'` (76,4%)** · **PLE**: **`'4'` (46,8%)** |
| **Chat diretta (`"What is the capital of France?..."`)** | **PLE**: **`'Paris\n\n*(Note: If'`** (`17,1%`) |
| **Chat ragionamento (`--think`)** | Emette `<think>` al **100,0%** traducendo correttamente *"The user asks in Italian: \"What is the capital..."* |
| **Vision BF16 (`--vision-test`, 0,89 GB)** | **27 blocchi (`dim=1152`) + `merger`**: carico **788 ms**, forward **898 ms**, RAM `797 → 1.631 → 781 MB` (`Avail=6.915 MB`) |
| **MTP BF16 (`--mtp`, 1,72 GB)** | Proiezione `fc_proj(2048×2048)` in **19 ms**, `RSS 778 → 794 MB` (`Avail=6.900 MB`) |

- **Analisi reale velocità BF16 puro (nessun errore)**:
  - **Batch prefill + NEON + pool C persistente + `POSIX_FADV_DONTNEED`**: ha ridotto il prefill da `78,37 s` a **`12,74 s`** (`2,59 tok/s`) mantenendo `MemAvailable` stabile a **`3.335 MB`** (zero saturazione RAM).
  - **Decode a `2,60 s/token` (`Pin=15/40`)**: è il **limite fisico del disco UFS 4.0** (`2,56 GB/s`): per ogni singolo token generato in BF16 puro passano dal disco `~5,23 GB` (`2,20 GB` strati non in RAM + `2,01 GB` esperti MoE attivi + `1,02 GB` `lm_head`), pari a ~2,04 s di sola lettura fisica più calcolo CPU/attesa esperti.
  - **Vision / Video reali + mRoPE 3D (`motore_qwen4.py`)**: aggiunto encoder visivo completo (27 blocchi `gelu_tanh` + `pos_embed` bilineare + RoPE assiale + `merger` `gelu_exact`) + `mrope_interleaved` 3D `[11, 11, 10]` e opzione `--image` / `--video` / `--think`.
  - **`dnl_studio.py` v5**: integrato `Qwen4-35B-A3B` BF16 in `~/storage/downloads/dnl_studio.py` con selettore **Chat / Vision** vs **Studio codice**, **Pensiero ON/OFF**, **PLE ON/OFF**, upload **Foto / Video** decodificati via Chrome Canvas (zero librerie extra in Termux), **Diagnostica** Vision+MTP e pulsante **Spazio** (con comando opzionale per rimuovere i vecchi `HybridDiffusion-4B*` e liberare ~17,25 GB).
  - Uso: `python ~/dnl/motore_qwen4.py --chat "Qual è la capitale d'Italia?"` · `--think` · `--image foto.jpg` · `--video clip.mp4` · `python ~/storage/downloads/dnl_studio.py`.

## Fix PLE, parità batch e verifica reale Vision in Opera (19 dic 2026)

- **Correzioni critiche applicate in `motore_qwen4.py`**:
  - Aggiunto residuo diretto `gated_value` mancante in `_run_ple` / `_run_ple_batch` (`h += gv + cout`).
  - Corretto wrapping `int64` con segno in `_ple_specs_for_hist` (helper `_i64` + modulo Python coerente con `torch.remainder`).
  - Dizionario `self.ple_conv` indicizzato per layer, `emb_dim`/`row_bytes`/`shard_starts` letti dinamicamente da `_load_ple_meta`, `norm_topk_prob`/`routed_scaling_factor` letti da `config.json`, scala `1.0 / self.hc` in Hyper-Connections.
- **Verifica reale Termux (`motore_qwen4.py --check`, screenshot 09:42)**:
  - `Pin=13/40 | Gate=sigmoid | Slot=4x224MB | RSS=1238MB Avail=3130MB | Boot=1.49s`
  - `[CFG] hc=4 eps=1e-06 gate=sigmoid exp=256/8 norm_topk=True rscale=1.0 ple=[1] gu_t=0 dn_t=0`
  - `[2+2_noPLE] pf=15.9s (2.58t/s) dec=2.8s | '4'(76.4%) '2'(8.2%) 'Ris'(4.8%)`
  - `[2+2_PLE  ] pf=17.1s (2.40t/s) dec=2.8s | '4'(99.3%) 'Qu'(0.1%) 'Ris'(0.1%)`
  - `[Roma_PLE ] pf=16.5s (2.48t/s) dec=2.9s | 'Roma'(99.4%) '**'(0.2%) ' Roma'(0.1%)`
  - `[PARITY 4t] max_diff=0.0002 cos=1.000000 top1_b=40 top1_s=40`
- **Verifica reale `dnl_studio.py` v5 in Opera (`127.0.0.1:8080`, screenshot 09:55)**:
  - `Qwen4-35B-A3B BF16 (113,6 GB · 13/40 RAM + slot)` · `RAM tok: 58 · RAM libera 3348MB`
  - Chat con campionamento `campiona_token()`: `"Ciao! Come posso aiutarti oggi?"`
  - Vision reale `[Foto 320×160]` (`"Come si chiamano i due personaggi nella foto?"`): `"Nella foto ci sono due personaggi del videogioco **Dragon Ball Z** (probabilmente un fighting game su GBA/PS2):"`
  - `Prefill: 19.82s · Decode: 19 tok (~0,31 tok/s · 3.19 s/tok)`
- **Conversione reale `~/dnl/Qwen4-35B-A3B-int8` verificata (screenshot 10:44)**:
  - `105.84 GB -> 54.41 GB (1.95x)` (`544` tensori quantizzati INT8 + `922` lasciati originali BF16/F32/I64, `2010` mappati su `33` shard)
  - Tempo: **`13m 19s`** · Picco RAM: **`213 MB`** · BF16 originale intatto
  - Fedeltà campione BF16 vs INT8 dequantizzato: `experts cos=0.999941 (1.10%)` · `ple cos=0.999979 (0.65%)` · `altri_text cos=0.999894 (1.45%)` · `lm_head cos=0.999875 (1.56%)` · `embed_tokens cos=0.999734 (2.29%)` · `mtp cos=0.999950 (1.00%)`
  - `--verify`: **`VERIFICA OK`** (`544/544` coppie `.q8/.scale`, tutti gli shard e header integri).
- **Supporto INT8 aggiunto e verificato su POCO F6 Pro (`motore_qwen4.py` + `dnl_studio.py`)**:
  - **Termux `--check` (pre-SDOT NEON FP32, screenshot 11:01)**: `Pin=39/40 | Gate=sigmoid | Slot=4x128MB | RSS=2115MB Avail=2873MB | Boot=3.74s` · `[2+2_noPLE] pf=12.1s (3.39t/s) dec=1.4s | '4'(78.8%)` · `[2+2_PLE] pf=12.3s (3.32t/s) dec=1.3s | '4'(99.6%)` · `[Roma_PLE] pf=13.3s (3.09t/s) dec=1.4s | 'Roma'(99.0%)` · `[PARITY 4t] max_diff=0.0002 cos=1.000000 top1_b=550 top1_s=550`.
  - **Opera `dnl_studio.py` (pre-SDOT NEON FP32, screenshot 11:14)**: `Qwen4-35B-A3B INT8 (54,4 GiB · 24/40 RAM + slot)`, `RAM libera 3182MB`, `"Ciao"` → `"Ciao! Come posso aiutarti oggi?"`, `Prefill: 6.57s · Decode: 10 tok (~0,67 tok/s · 1.49 s/tok)` (**2,14× più veloce di BF16 `3.19 s/tok`** e **3,0× sul prefill vs `19.82 s`**).
  - **Upgrade ARM `SDOT` (`vdotq_s32`) + pin/profiler in `motore_qwen4.py`**: compilazione `-march=armv8.2-a+dotprod`, quantizzazione attivazioni gruppo-32 `quant_f32_g32` + `dot_i8_sdot`/`dot_i8_sdot_4tok` su lineare/MoE/lm_head, work-stealing dinamico anti-straggler sui 5 core, slot INT8 96 MB, telemetria `[PROF tok]` e flag `--no-sdot`.
  - **Termux `--check` `INT8+SDOT` (screenshot 12:20, prima dello striping `lm_head`)**: `Pin=40/40 | Gate=sigmoid | Slot=4x96MB | RSS=2164MB Avail=2786MB | Boot=4.38s` · `[2+2_noPLE] pf=9.5s (4.30t/s) dec=1.2s | '4'(80.7%)` · `[2+2_PLE] pf=9.2s (4.46t/s) dec=1.2s | '4'(99.7%)` · `[Roma_PLE] pf=9.1s (4.53t/s) dec=1.2s | 'Roma'(99.4%)` · `[PROF tok] tot=1178ms (io=839ms cpu=275ms) | io(fix=0 exp=495 ple=3 lm=342) | cpu(att=159 moe=96 ple=2 lm=18)` · `[PARITY 4t] max_diff=11.4353 cos=0.647591 top1_b=550 top1_s=248069`.
  - **Confronto A/B `--no-sdot` (screenshot 12:31)**: `Pin=9/40 | Slot=4x96MB | RSS=574MB Avail=2471MB | Boot=0.93s` · `[2+2_noPLE] pf=12.4s (3.31t/s) dec=1.6s | '4'(78.8%)` · `[2+2_PLE] pf=12.5s (3.28t/s) dec=1.7s | '4'(99.6%)` · `[Roma_PLE] pf=11.6s (3.53t/s) dec=1.7s | 'Roma'(99.0%)` · `[PROF tok] tot=1669ms (io=1190ms cpu=353ms) | io(fix=78 exp=783 ple=3 lm=326) | cpu(att=214 moe=97 ple=2 lm=40)` · **`[PARITY 4t] max_diff=0.0001 cos=1.000000 top1_b=550 top1_s=550`**. Conferma zero bug nei loop dinamici/slot e misura il guadagno CPU reale di `SDOT`: `cpu_att 214→159 ms (-26%)`, `cpu_lm 40→18 ms (2,2×)`, `cpu_moe 97→96 ms`.
  - **Diagnostica kernel ARM64 `SDOT` e layer-by-layer**: `MM 8192×2048/2048×4096/1×2048`: **`b_vs_s=0.000000`** (`sdot_vs_fp=0.5045/0.6964/0.0768`) · `MOE_SYNTH b_vs_s=6.1035e-05` · **`DET_PREFILL=0.0`** · `L00–L09` tutti `< 0.0001`, poi divergenza progressiva `L10 (0.000123) → L11 (0.000883) → L12 (0.001369) → L13 (0.003509) → L14 (0.010085) → L15 (0.046969) → L16 (0.052835) → L39 (6.747)`. Nota onesta: i kernel `SDOT` sono esatti; la differenza tra batch e singolo token su 40 layer nasce da micro-scarti di ordine di somma FP32 che fanno scattare arrotondamenti a scatti `±1` in `quant_f32_g32`.
  - **Upgrade 4-stripe `lm_head` + sort crescente `top_idx` (screenshot 12:37)**: dividendo ogni chunk di `lm_head` (`96 MB`) in 4 `pread` paralleli allineati a 4 KB (`QD=4` invece di `count==1`), `io(lm)` scende da **`342 ms` a `192 ms` (-44%, `2,65 GB/s`)**! Risultato reale: `Pin=37/40 | Slot=4x96MB | RSS=2011MB Avail=2560MB | Boot=1.88s` · `[2+2_noPLE] pf=9.5s (4.33t/s) dec=1.1s | '4'(80.6%)` · `[2+2_PLE] pf=9.5s (4.32t/s) dec=1.1s | '4'(99.7%)` · `[Roma_PLE] pf=8.7s (4.69t/s) dec=1.0s | 'Roma'(99.4%)` · **`[PROF tok] tot=1022ms (io=696ms cpu=263ms) | io(fix=3 exp=499 ple=3 lm=192) | cpu(att=157 moe=84 ple=1 lm=21)`** (**`~0,98 tok/s`**!) · `[PARITY 4t] max_diff=12.2651 cos=0.641268 top1_b=550 top1_s=248069`.

## Preset INT8 veloce sicuro `~1,62 tok/s` e passaggio a INT4 `dnl_q4_g32_v1` (19 dic 2026)

- **Esperimenti I/O su Qwen4 INT8 (tutti misurati su POCO F6 Pro, guardia `--min-liberi 1800` attiva)**:
  - **Vinto (`~1,62 tok/s`, promosso a default sicuro per INT8/INT4 in `motore_qwen4.py`)**: combinazione `io=12 + --exp-lm-pin (~520 MB `lm_head` in RAM) + --exp-overlap (prefill/decode sovrapposti su esperti) + --exp-no-fadvise` (evita overhead `DONTNEED` su chunk già residenti quando `Avail` è alto; la guardia `1800 MB` resta sempre attiva e il cleanup chiude pulito) → su Termux `--check` (`Pin=40/40`) scende da `1.022 ms/tok` a **`619 ms/tok (~1,62 tok/s)`** e prefill **`~12,9 tok/s`**.
  - **Scartati dopo test reale (non migliorano o degradano)**: `--exp-row4` (`dot_i8_sdot_4rows`, neutro/leggermente peggio per pressione registri), `--exp-lm-cauchy` (stima parziale `lm_head` meno pulita senza risparmio reale rispetto a `lm_pin`), `--exp-scale-cache` (`122 MB` separati, superfluo), `--io 16` (contesa extra senza guadagno oltre `12`), `--exp-topk 6` (lossy, cambia i pesi MoE).
- **Verifica reale Opera Mobile `dnl_studio.py` con base INT8 veloce (screenshot 15:31)**:
  - `Qwen4-35B-A3B INT8 (54,4 GiB · 30/40 RAM + slot · lm_pin,io=12)`: **`Prefill: 11.05s · Decode: 92 tok (~1,03 tok/s · 0.97 s/tok)`**, generando codice HTML/CSS completo (`<title>Tetris</title>`) con **`RAM libera 4534MB`**.
  - Differenza spiegata rispetto a `~1,62 tok/s` CLI: dentro `dnl_studio` (`+700–900 MB` tra browser/Python/KV cache), la guardia di sicurezza `--min-liberi 1800` ferma il pinning a **`30/40`** strati invece di `40/40`, quindi gli ultimi `10` strati continuano a passare dal disco (~0,3–0,4 s extra/token). Il comportamento di `4534 MB` liberi è sano e normale perché i processi UFS non saturano la RAM fisica.
- **`dnl_studio.py v6.2` (fix interfaccia Opera Mobile + chiarezza RAM + `qwen4_int4`)**:
  - Compattati header mobile (brand + pill troncata su 1 riga, barra azioni scorrevole in orizzontale, zero wrap su 4–5 righe), textarea composer più bassa e fissa (`flex-shrink: 0`) così resta ampio spazio alla chat.
  - Barra stato RAM chiarita in **`KV: <tok> · App: <RSS>MB · Libera: <MemAvail>MB`** leggendo sia `VmRSS` del processo sia `MemAvailable` di sistema.
  - Aggiunta selezione e priorità auto-avvio **`qwen4_int4 -> qwen4_int8 -> qwen4 -> 4B`** e supporto `~/dnl/Qwen4-35B-A3B-int4`.
- **Conversione reale `~/dnl/Qwen4-35B-A3B-int4` (`dnl_q4_g32_v1`, screenshot 16:23, MISURATA)**:
  - `105.84 GB -> 30.87 GB (3.43x)` (**`544 Q4 + 0 Q8 + 922 originali`**, `2.010` tensori su `33` shard).
  - Tempo: **`18m 45s`** (`~95–96 MB/s`) · Picco RAM: **`265 MB`** · `--verify`: **`VERIFICA OK`** (`.q4=544 / .scale=544`).
  - Fedeltà campione (BF16 vs Q4 dequantizzato): `altri_text cos=0.993769 (11,21%)` · `embed_tokens cos=0.992644 (12,19%)` · `experts cos=0.994706 (10,34%)` · `lm_head cos=0.993922 (11,08%)` · `mtp cos=0.994848 (10,19%)` · `ple cos=0.995367 (9,67%)`.
- **Verifica reale Opera Mobile `dnl_studio.py v6.2` con `Qwen4-35B-A3B INT4` + Vision (screenshot 16:42, MISURATA)**:
  - `Qwen4-35B-A3B INT4 (33.1 GB · 40/40 RAM + slot · lm_pin,io=12)` · `KV: 211 · App: 1891MB · Libera: 3840MB`.
  - Lettura reale screenshot Android (`Media 320px`, `Pensiero OFF`, `PLE ON`): descrive correttamente orario `12:45`, schermo info dispositivo (`"Detailed information and specifications"`) e parametri sotto.
  - Velocità reale misurata: **`Prefill: 11.90s · Decode: 141 tok (~2,04 tok/s · 0.49 s/tok)`** (esattamente **2×** rispetto a INT8 `~1,03 tok/s` in Opera, con tutti e `40/40` gli strati fissi + `lm_head` in RAM e `3.840 MB` liberi!).
- **Verifica reale Termux `--check` `INT4+SDOT` v5.0 (screenshot 16:59, MISURATA)**:
  - `DNL Qwen4 INT4+SDOT | Pin=28/40 | Gate=sigmoid | Slot=4x64MB | MODE=io=12,ovl,lm_pin,nofadv | RSS=1398MB Avail=2402MB | Boot=1.57s`.
  - `[2+2_noPLE] pf=8.2s (4.99t/s) dec=0.8s | '4'(83.9%) | gen='4'` · `[2+2_PLE] pf=7.5s (5.44t/s) dec=0.6s | '4'(99.7%) | gen='4'` · `[Roma_PLE] pf=7.2s (5.69t/s) dec=0.6s | 'Roma'(99.3%) | gen='Roma'`.
  - **`[PROF tok] tot=623ms (io=231ms cpu=359ms) | io(fix=2 exp=227 ple=2 lm=0) | cpu(att=180 moe=166 ple=2 lm=11)`** · `[PARITY 4t] max_diff=10.9499 cos=0.792880` (atteso con attivazioni `SDOT`, identico a INT8 `0.64`).
  - Diagnosi da `[PROF tok]`: `cpu_moe` su INT4 (`166 ms`) risultava **2× più lento** che su INT8 (`84 ms`) per spacchettamento nibble/scale `bf16` 1-riga-per-volta, e `io_exp` (`227 ms`) rileggeva 320 expert/token lasciando 2,4–3,8 GB liberi inutilizzati.
- **`motore_qwen4.py v5.1` — Hot-Expert Reservoir + `dot_q4_sdot_r4` + `gdn_step_mt` (fix `SlotBuffer.ensure`, screenshot 09:27, MISURATO su Termux)**:
  - `DNL Qwen4 INT4+SDOT | Pin=33/40 | Gate=sigmoid | Slot=4x64MB | MODE=io=12,ovl,lm_pin,nofadv,res=177 | RSS=1582MB Avail=2510MB | Boot=1.74s`.
  - `[2+2_noPLE] pf=7.7s (5.33t/s) dec=0.9s | '4'(83.1%)` · `[2+2_PLE] pf=7.4s (5.50t/s) dec=0.6s | '4'(99.7%)` · `[Roma_PLE] pf=7.1s (5.77t/s) dec=0.6s | 'Roma'(99.2%)`.
  - **`[PROF tok] tot=640ms (io=229ms cpu=376ms) | io(fix=2 exp=224 ple=3 lm=0) | cpu(att=168 moe=197 ple=2 lm=9) | res=47/320(14%,177/177)`** · `[PARITY 4t] max_diff=13.0458 cos=0.786280 top1_b=2 top1_s=2`.
  - **Lettura onesta A/B vs v5.0 (`tot=623ms`)**: migliorano **prefill** (`5.44→5.50 t/s`, `5.69→5.77 t/s`), **`cpu(att)`** (`180→168 ms`), **`cpu(lm)`** (`11→9 ms`) e il **`PARITY`** (`top1_b=2 top1_s=2`). Peggiora invece **`cpu(moe)`** (`166→197 ms`, **+31 ms**) perché `v5.1` lancia 2 chiamate C/Python separate per layer (`hits` + `misses`) con array `ctypes` ricostruiti ogni volta + `r4` dentro `q4_moe` che alza pressione sui registri. Il Reservoir `177/177` ha già assorbito `47/320` (`14%`) di expert a freddo dopo pochi token, mantenendo `Avail=2510MB`.

- **`motore_qwen4.py v5.1` — confronto A/B `--no-reservoir` (screenshot 09:34, MISURATO)**:
  - `Pin=18/40 | MODE=io=12,ovl,lm_pin,nofadv | RSS=1036MB Avail=2295MB | Boot=1.35s`.
  - `[2+2_noPLE] pf=8.4s (4.89t/s) | '4'(87.2%)` · `[2+2_PLE] pf=7.8s (5.27t/s) | '4'(99.8%)` · `[Roma_PLE] pf=7.2s (5.66t/s) | 'Roma'(99.3%)`.
  - **`[PROF tok] tot=736ms (io=297ms cpu=397ms) | io(fix=2 exp=294 ple=2 lm=0) | cpu(att=211 moe=177 ple=2 lm=8)`** · `[PARITY 4t] max_diff=10.5163 cos=0.829573 top1_b=2 top1_s=332`.
  - **Verdetto scientifico**: `dot_q4_sdot_r4` su **`lm_head`** ha vinto netto (`11→9→8 ms`, **-27%**). Lo split `hits`/`misses` (`197 ms` vs `177 ms` senza Reservoir) e `r4` dentro `q4_moe` (`177 ms` vs `166 ms` v5.0) **perdono su `cpu(moe)`**. Il salto `640→736 ms` sul totale dipende soprattutto dalla meno RAM libera al boot (`Pin=18/40` invece di `33/40`).

## Wan2.2-TI2V-5B — Ispezione reale su Termux (20 dic 2026)

- Cartella `~/dnl/Wan2.2-TI2V-5B` (**`32 GB`**):
  - **DiT (`WanModel`, 3 shard `.safetensors`, `20,0 GB`, `825` tensori tutti `F32`)**: `num_layers=30`, `dim=3072`, `ffn_dim=14336`, `num_heads=24`, `in_dim=48`, `out_dim=48`, `freq_dim=256`, `text_len=512`. `patch_embedding [3072,48,1,2,2]`, `time_projection.1 [18432,3072]`, `head.head [192,3072]`.
  - **Text Encoder (`models_t5_umt5-xxl-enc-bf16.pth`, `11,36 GB`, ZIP `246` entry, `242` tensori `BF16`)**: `24` blocchi, `token_embedding [256384,4096]`, `attn [4096,4096]`, `ffn [10240,4096]`, `pos_embedding [32,64]`.
  - **VAE (`Wan2.2_VAE.pth`, `2,82 GB`, ZIP `200` entry, `196` tensori `F32`)**: `encoder.conv1 [160,12,3,3,3]`, `decoder.head.2 [12,256,3,3,3]` (pixel-unshuffle/shuffle 2×2).
- **Conversione reale `~/dnl/Wan2.2-TI2V-5B-int4` (screenshot 10:03, MISURATA)**:
  - **`31.83 GB -> 8.34 GB (3.82x)`** | **Picco RAM: `288 MB`** | **`VERIFICA OK`** (`Spazio libero: 130.24 GB`).
  - **DiT**: `3 shard` -> **`2,73 GiB`** (`1429.3 + 1344.5 + 25.9 MB`, `Q4=301 / scale=301`).
  - **UMT5-XXL**: `10.58 -> 2.98 GB` (`Q4=169 / scale=169, COPY=73`, `112.1s`).
  - **VAE**: `2.63 GB` F32 lossless (`COPY=196`, `4.7s`).
  - Fedeltà campione: `DiT attn cos=0.996004 (8.97%)` · `DiT ffn cos=0.994885 (10.16%)` · `DiT other cos=0.995938 (9.05%)` · `UMT5 attn cos=0.995086 (9.96%)` · `UMT5 embed cos=0.995088 (9.96%)` · `UMT5 ffn cos=0.995286 (9.75%)`.

## Da verificare / Prossimi step concordati

- **Modello video (`~/dnl/Wan2.2-TI2V-5B-int4`)**: leggere le chiavi `decoder.*`/`conv2` da `wan2_manifest.json` e scrivere il runner video a slot (UMT5 -> DiT -> VAE -> MP4/PNG).
- **Qwen4 INT4 `v5.2` (opzionale)**: tenere `r4` solo su `att`/`lm` + `gdn_step_mt` e ripristinare `q4_moe` singolo pulito (`~166 ms`).
- **Gemma 4 E4B**: download e studio/test del nuovo modello Google sul dispositivo.

Uso di `motore_v2.py`: `cd ~/storage/downloads && python motore_v2.py --fissi 1.5 "testo" 8` oppure `cd ~/storage/downloads && python motore_v2.py --fissi 1.5 --chiedi`. Richiede `motore_parole.py`, `tokenizzatore.py`, `chiedi.py` e il pacchetto `clang`.
