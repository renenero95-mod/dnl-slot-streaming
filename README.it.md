# DNL — Dynamic Neural Library (Slot Streaming su Smartphone)

**Esecuzione di `Qwen/Qwen4-35B-A3B` in BF16 puro originale (113,65 GB), INT8 separato (`54,41 GB`) e INT4 separato (`30,87 GB`) su uno smartphone da 12 GB di RAM (POCO F6 Pro, Snapdragon 8 Gen 2, Termux) tramite uno scheduler unificato a 4 slot.**

> 🇬🇧 Looking for English? Read **[`README.md`](./README.md)**

## Cos'è DNL

Di solito, per avviare un modello AI locale serve che entri tutto in RAM. **DNL (Dynamic Neural Library)** tratta invece il modello salvato su memoria interna UFS 4.0 come una **grande biblioteca**: in RAM entra solo ciò che serve in quel momento, passando attraverso **4 slot fissi** con controllo esplicito della RAM libera (`--min-liberi 1800` MB) e pulizia della cache (`POSIX_FADV_DONTNEED` quando attiva).

Sul **POCO F6 Pro (11,7 GB RAM, 512 GB UFS 4.0, Snapdragon 8 Gen 2)** in puro Termux (senza PyTorch, `transformers` o `llama.cpp`):

- **`Qwen/Qwen4-35B-A3B-int4` (cartella separata `30,87 GB`, convertito sul telefono `105,84 -> 30,87 GB (3,43×)` in `18m 45s` con `265 MB` picco RAM, `VERIFICA OK`)**:
  - **Verifica reale Opera Mobile (`dnl_studio.py` v6.2 + `motore_qwen4.py` v5.0, `40/40 RAM + lm_pin + io=12`)**: analizza uno screenshot Android (`320px`) in italiano a **`~2,04 tok/s` (`0,49 s/tok`, `141 tok`, prefill `11,90 s`)**, mantenendo **`App: 1.891 MB` e `RAM libera: 3.840 MB`**.
  - Formato `dnl_q4_g32_v1`: 4 bit a gruppi da 32 (`U8` `[-7..+7]` con bias `+8`) + scala `BF16`, con kernel nativi ARM64 `vdotq_s32` SDOT.
- **`Qwen/Qwen4-35B-A3B-int8` (cartella separata `54,41 GB`, convertito sul telefono in `13m 19s` con `213 MB` di RAM)**:
  - **Base `INT8+SDOT` + 4-stripe `lm_head` (v4.2)**: decode **`1.022 ms/tok (~0,98 tok/s)`**, prefill **`8,7–9,5 s (4,32–4,69 tok/s)`**, `2+2_PLE` **`'4'` (99,7%)**, `Roma_PLE` **`'Roma'` (99,4%)**.
  - **Base veloce sicura (`motore_qwen4.py` v4.3+)**: `io=12 + --exp-lm-pin + --exp-overlap + --exp-no-fadvise` → su CLI Termux (`Pin=40/40`) **`619 ms/tok (~1,62 tok/s)`** e prefill **`~12,9 tok/s`**; su **Opera Mobile (`dnl_studio.py`)** **`~1,03 tok/s` (`0,97 s/tok`, prefill `11,05 s`)** con `Pin=30/40` e `MemAvailable = 4.534 MB`.
- **`Qwen/Qwen4-35B-A3B` BF16 puro (113,65 GB, 33 shard, 1.466 tensori)**:
  - Avvio in **1,49–2,73 s**, prefill **`12,74 s (2,59 tok/s)`**, decode **~0,31–0,39 tok/s (`2,56–3,19 s/tok`)** con Vision reale su Foto in Opera.

## Come funziona

![Pipeline degli slot: lo slot 1 calcola lo strato corrente mentre gli altri leggono, convertono e mettono in coda i successivi](docs/images/slot-pipeline.jpg)

*Pipeline degli slot (interfaccia dei primi test con il modello 4B): mentre lo slot 1 calcola lo strato corrente, gli altri leggono i prossimi strati dalla memoria UFS 4.0, convertono BF16 -> float32 e tengono pronto il precaricamento, così il calcolo non aspetta il disco.*

![Test iniziale con 2, 3, 4, 6 e 8 slot: con 4 slot il compromesso migliore](docs/images/slot-count-benchmark.jpg)

*Esperimento iniziale sul piccolo modello di prova 4B (`HybridDiffusion-4B`, 32 strati), non su Qwen4-35B-A3B: con 4 slot l'attesa di lettura scende a 0,5 s usando meno di 1 GB di RAM. I risultati di Qwen4-35B-A3B sono in [`BENCHMARKS.md`](./BENCHMARKS.md).*

## Lavori correlati

DNL non è il primo approccio che fa girare modelli più grandi della memoria leggendo i pesi dallo storage. Lavori vicini:

- [llama.cpp](https://github.com/ggml-org/llama.cpp): caricamento dei file con `mmap`, lasciando la gestione alla cache di pagine del sistema operativo.
- [LLM in a Flash](https://arxiv.org/abs/2312.11514) (Apple, 2023): inferenza da memoria flash con windowing e row-column bundling.
- [PowerInfer-2](https://arxiv.org/abs/2406.06282) (2024): inferenza LLM su smartphone con scheduling a grappoli di neuroni e pipeline di I/O dallo storage.
- [FlexGen](https://arxiv.org/abs/2303.06865) (2023) e [AirLLM](https://github.com/lyogavin/airllm): spostano i pesi su RAM/disco per far girare modelli grandi su GPU piccole.

Cosa prova a fare di diverso DNL (ambito, **non** una dichiarazione di velocità):

- Uno **scheduler esplicito a 4 slot** di dimensione fissa che limita la RAM, con una guardia rigida sulla RAM libera (`--min-liberi`), invece di affidarsi alla cache di pagine del sistema.
- Il **checkpoint BF16 originale non modificato** (`113,65 GB`) gira direttamente; le versioni INT8/INT4 separate si convertono sul telefono con soli ~200-265 MB di RAM di picco.
- Uno **stack autonomo per Termux**: senza PyTorch, `transformers` o `llama.cpp`, con kernel C scritti apposta (ARM NEON / SDOT).
- **Misure aperte**, compresi gli esperimenti scartati (vedi [`docs/check_history.md`](./docs/check_history.md)).

Tutti i numeri di questa repository vengono da un solo dispositivo (POCO F6 Pro); non c'è un confronto diretto con i progetti sopra.

## Comandi rapidi (Termux)

```bash
# 1. Verifica motori INT4 / INT8 / BF16
python ~/dnl/motore_qwen4.py -m ~/dnl/Qwen4-35B-A3B-int4 --check
python ~/dnl/motore_qwen4.py -m ~/dnl/Qwen4-35B-A3B-int8 --check
python ~/dnl/motore_qwen4.py --check

# 2. Avvia interfaccia web DNL Studio v6.2 (apri http://127.0.0.1:8080)
python ~/storage/downloads/dnl_studio.py

# 3. Conversione INT4 separata (non tocca il BF16 originale)
python ~/storage/downloads/quantizza_qwen4_int4.py --dry-run
python ~/storage/downloads/quantizza_qwen4_int4.py
python ~/storage/downloads/quantizza_qwen4_int4.py --verify
```

## Stato e ambito

- **Wan 2.2 (video) non è ancora incluso.** È ancora in fase di sperimentazione sul telefono: il runner video e il suo convertitore non fanno parte di questa repository. La modalità «Video (Wan 2.2)» in `dnl_studio.py` è solo un segnaposto e non genera video.
- **Tutto è stato sviluppato e misurato solo su smartphone** (POCO F6 Pro, Android, Termux). Tutti i benchmark vengono da quel dispositivo.
- **Il metodo non è legato al telefono.** Leggere un modello dalla memoria attraverso pochi slot di RAM fissi dovrebbe funzionare anche su PC, ma **non è stato provato**. I kernel C hanno versioni scalari per CPU non ARM (più lente, senza NEON/SDOT) e il codice presuppone un sistema di tipo Linux (`/proc/meminfo`, `pread`, `posix_fadvise`). Servirà adattare percorsi e impostazioni; per il PC vanno rifatte le misure.

## Nota di sicurezza

`dnl_studio.py` non ha autenticazione e può compilare/eseguire i file di codice creati nella sua cartella progetti. Di default ascolta solo su `127.0.0.1` (il telefono stesso). **Non usare `--lan` su reti Wi-Fi pubbliche o non fidate**: chiunque raggiunga la porta potrebbe eseguire codice sul dispositivo.

## Licenza

Codice e documentazione sono rilasciati con licenza [MIT](./LICENSE). I pesi dei modelli restano soggetti alle rispettive licenze ufficiali e non sono inclusi in questo archivio.
