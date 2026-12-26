# Report Tecnico Vivo — Modulo Query Parsing Strutturato (VAKRA Task 2)

> **Scopo di questo documento**: raccogliere in modo rigoroso, tracciabile e pronto per la stesura del paper (Overleaf, max 6 pagine) e della discussione (20 minuti) **tutti i dati empirici, le tabelle, le scelte progettuali, gli esempi qualitativi e le giustificazioni metodologiche** emersi passo dopo passo dallo sviluppo di `agents/custom/query_parser.py`.
>
> **Regola di manutenzione**: questo file viene aggiornato **obbligatoriamente al termine di ogni step (`S0`–`S7`)**, prima del commit checkpoint Git `[S<n>]`, come previsto dal protocollo operativo in `docs/nello_query_parser_plan.md`.

---

## Metadati & Stato del Report

- **Autore modulo**: Nello
- **Task benchmark**: VAKRA — Task 2 (`capability_2_dashboard_apis`: *Large-Scale Tool Selection*)
- **Modulo target**: `agents/custom/query_parser.py`
- **Branch di lavoro**: `feat/query-parser` (base: `dev` @ `476ac85`)
- **Step documentati**: `S0` (DONE), `S1` (DONE), `S2` (DONE) — *prossimo aggiornamento previsto: fine `S3`*
- **Ultimo aggiornamento**: `2026-12-26`

---

## Contesto & Motivazione Architetturale (per Introduzione / Problem Statement del paper)

Dalla baseline del gruppo su **VAKRA Task 2** (`LangGraphReActAgent` + `ToolShortlister` `all-MiniLM-L6-v2` su solo `name: description`, `top_k=20`, `Qwen2.5-14B-Instruct`, valutata su `144` query di 3 domini: `hockey`, `shakespeare`, `music_tracker`; dettaglio completo in `docs/riepilogo_setup_e_baseline.md`):

- **Tool Recall@K globale** (tutti i 40 domini di `data/train`, `1.860` query): `R@5 = 75,54%`, `R@10 = 85,48%`, `R@20 = 92,37%`, `R@30 = 95,27%`, `R@50 = 97,63%`.
- **End-to-end baseline (`144` query, Judge locale con `91,8%` di accordo rispetto a Groq)**: `ExactMatch = 85/144 (59,0%)`, `CorrectnessJudge extra = +4`, `Accuracy finale = 51/144 (35,4%)`.
- **Tassonomia dei `93` fallimenti**:
  1. `19/144 (13,2%)` — **Shortlister miss**: l'endpoint corretto resta fuori dai top-20 (con crolli marcati su domini ostici come `music_tracker`, dove `R@20 = 63,2%`).
  2. `36/144 (25,0%)` — **Selezione/chiamata API errata**: l'endpoint giusto è tra i top-20, ma l'agente seleziona un endpoint simile sbagliato oppure passa parametri errati/inventati.
  3. `38/144 (26,4%)` — **Risposta non grounded**: API e dati corretti, ma la sintesi LLM aggiunge stime/calcoli extra bocciati dal `GroundednessJudge`.

**Ruolo del Query Parser strutturato (`agents/custom/query_parser.py`)**:
Il modulo mira ad attaccare i primi due colli di bottiglia (`38,2%` dei fallimenti combinati) estraendo dalla domanda in linguaggio naturale un **contratto JSON standard e opzionale** (`parsed_query: dict | None`):

```python
{
    "operation": "avg | count | sum | min | max | list | other",
    "target_output": ["..."],
    "params": [
        {"hint": "...", "value": "...", "type": "int | float | str | bool"}
    ],
}
```

**Principio di modularità e rigore sperimentale**:
1. Tutti i consumatori a valle (`scorers.py` di Riccardo, `hybrid_shortlister.py` di Matilde, `tool_executor.py` di Jacopo) accettano `parsed_query=None` come default sicuro, garantendo **zero regressioni** in caso di errore o disattivazione in ablation.
2. Il modulo è sottoposto a un **Gate Go/No-Go standalone (~95%)** prima dell'integrazione (Step `S5`): se l'accuratezza intrinseca non è sufficientemente alta, il modulo resta spento per default e l'esperimento viene comunque documentato come risultato negativo motivato nel paper.

---

## Step S0 — Setup Sperimentale, Split Anti-Leakage e Infrastruttura Locale

**Stato**: `DONE` · **Checkpoint Git base**: `476ac85` (allineato a `dev`) · **Data**: `2026-12-26`

### S0.1 — Dataset pubblico e protocollo di split anti-leakage (`configs/splits.json`)

Non avendo accesso al test set gated ufficiale (`VAKRA-GatedTest`, rilasciato per SemEval 2027), il team lavora sui **40 domini pubblici** di `data/train/capability_2_dashboard_apis/` (`1.860` query totali). Per garantire una valutazione scientificamente valida senza data leakage, lo split è stato congelato a priori in `configs/splits.json` con granularità **per intero dominio** (zero overlap di dominio tra sviluppo e test finale).

| Split | Domini | % Domini | Query | % Query | Stratificazione per # API (`Large >140` / `Medium 80–140` / `Small <80`) | Scopo |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`dev`** | 32 | 80,0% | 1.546 | 83,1% | `7 Large / 13 Medium / 12 Small` | Sviluppo, EDA, tuning prompt/regole/pesi, error analysis |
| └ `dev_ablation` *(⊂ `dev`)* | 6 | 15,0% | 222 | 11,9% | `2 Large / 2 Medium / 2 Small` | Sottoinsieme rapido fisso per ablation end-to-end (`hockey`, `world_development_indicators`, `shakespeare`, `food_inspection`, `computer_student`, `music_tracker`) |
| **`holdout`** | 8 | 20,0% | 314 | 16,9% | `2 Large / 3 Medium / 3 Small` | **Busta chiusa**: mai ispezionato fino alla valutazione finale su Groq (`soccer_2016`, `books`, `beer_factory`, `disney`, `airline`, `college_completion`, `european_football_1`, `mental_health_survey`) |
| **Totale** | **40** | **100%** | **1.860** | **100%** | **`9 Large / 16 Medium / 15 Small`** | Dataset pubblico Task 2 completo |

**Giustificazioni metodologiche chiave (per sezione *Experimental Setup* del paper)**:
1. **Zero domain overlap**: dividere per domini interi (e non casualmente per query) testa la reale generalizzazione a **nuovi cataloghi API e nuovi domini** mai visti in fase di sviluppo.
2. **Stratificazione preservata**: l'`holdout` replica fedelmente la distribuzione di difficoltà/taglia del dataset completo (`25,0% Large / 37,5% Medium / 37,5% Small` vs `22,5% / 40,0% / 37,5%` totale).
3. **Anti-leakage rigoroso**: tutti i 5 domini già ispezionati nella fase di esplorazione iniziale/baseline (`hockey`, `shakespeare`, `music_tracker`, `computer_student`, `mondial_geo`) sono collocati in `dev`.
4. **Sicurezza rate-limit TPM (Groq)**: i 3 domini con `tool_response` SQL enormi (`movie_platform.json` `2,10 GB`, `talkingdata.json` `566,9 MB`, `bike_share_1.json` `330,6 MB`) restano in `dev`, mentre tutti gli 8 domini `holdout` hanno file `output/*.json` compatti (`9,4 KB` – `72,2 KB`, risposta singola max `10.812` caratteri in `books`), evitando saturazione del limite `8.000 TPM` di Groq nella valutazione finale.

### S0.2 — Verifica empirica sulla cardinalità dei tool in Task 2

Verificati in locale tutti e **40/40** i file `input/*.json` e `output/*.json` (inclusi `talkingdata.json` con `97` query e `movie_platform.json` con `150` query):
- **Query con 1 solo tool**: **`1.860 / 1.860` (`100,0%`)**
- **Query multi-tool (`>1`)**: **`0`**
- **Query senza tool (`0`)**: **`0`**

**Implicazione di design**: ogni domanda in VAKRA Task 2 mappa a **un singolo endpoint atomico**. Questo valida strutturalmente il contratto del Query Parser (`1` campo `operation` singolo + `1` lista piatta `params`), escludendo la necessità di piani multi-step all'interno del parser stesso.

### S0.3 — Setup software e infrastruttura LLM locale (riproducibilità)

- **Ambiente Python**: `.venv` isolato con **Python `3.12.6`** (evitando Python `3.14` di sistema per piena compatibilità wheel AI/ML) e dipendenze core (`pydantic 2.14.4`, `openai 3.76.1`, `langchain-openai 1.8.11`, `python-dotenv 1.2.5`, `pytest 9.2.0`, `huggingface_hub 2.8.0`, `pyyaml`, `tqdm`).
- **Hardware locale (sviluppo Query Parser)**: Intel i7-13620H, 16 GB RAM DDR5, **NVIDIA GeForce RTX 4050 Laptop (6.141 MiB VRAM, driver 621.14)**.
- **Scelta runtime & modello**:
  - **Motore**: `llama-server.exe` (`llama.cpp` release **`b13721`**, build Windows **CUDA 12.4** + runtime `cudart` in `C:\local-llm\llama-cpp\`), configurato su endpoint OpenAI-compatibile `http://localhost:8080/v1` (launcher `C:\local-llm\start_qwen7b.ps1`).
  - **Perché `llama-server` e non Ollama**: nel repo `agents/llm.py` configura `ChatOllama` con `num_ctx=65536`, che saturerebbe i 6 GB di VRAM. Con `llama-server` controlliamo esplicitamente `-ngl 99 -c 8192 -fa on` e disponiamo di **constrained decoding nativo tramite `response_format={"type": "json_schema", ...}` (grammatiche GBNF)**, garantendo conformità sintattica allo schema Pydantic.
  - **Modello**: `Qwen2.5-7B-Instruct-Q4_K_M.gguf` (`bartowski/Qwen2.5-7B-Instruct-GGUF`, `4.683.074.240` byte = `4,361 GiB`) — stessa famiglia del `Qwen2.5-14B-Instruct` usato nella baseline di gruppo (coerenza di prompt/comportamento e confronto `7B` vs `14B` diretto in `S5`).
- **Esito smoke test GPU (`S0`)**:
  - Tempo di caricamento server: **`6,63 s`**.
  - VRAM occupata con offload totale (`-ngl 99 -c 8192 -fa on`): **`4.813 / 6.141 MiB`** (`~1,33 GB` di margine libero).
  - Chiamata structured output (`temperature=0.0`, `json_schema` strict) sulla query di esempio *"How many coaches worked a temporary term in the year 2007?"*: JSON **100% conforme allo schema** al primo tentativo (`5.373 ms` a freddo con compilazione iniziale della grammatica; `49` prompt token, `120` completion token).
  - *Osservazione diagnostica immediata dallo zero-shot*: senza istruzioni dettagliate/few-shot, il modello ha restituito `"2007"` come stringa pur marcando `"type": "int"` e ha inserito il sostantivo target `"coaches"` dentro `params` — conferma l'utilità di EDA (`S1`), few-shot e post-processing deterministico (`S4`).

---

## Step S1 — Analisi Esplorativa dei Dati (EDA) sul Solo Dev-Set

**Stato**: `DONE` · **Checkpoint Git**: `8f28885` (tag `qp-s1`) · **Data**: `2026-12-26`  
**Script riproducibile**: `scripts/explore_task2_queries.py` · **Artefatto JSON grezzo**: `output/query_parser_eda.json`

### S1.1 — Metodologia dell'EDA

Per evitare qualsiasi contaminazione, `scripts/explore_task2_queries.py` accetta esclusivamente `--split dev` o `--split dev_ablation` (rifiuta a codice `holdout`). Per gestire in sicurezza i file di grandi dimensioni su 16 GB RAM (`movie_platform.json` 2,10 GB, `talkingdata.json` 567 MB, `bike_share_1.json` 331 MB), è stato implementato uno **scanner JSON streaming a memoria `O(1)`** basato su regex compilate in C che salta `answer` e `tool_response` (auto-verificato contro `json.loads` su `trains.json`, completamento di tutti i 32 domini in `69 s`).

Oltre ai file GT `output/*.json`, lo script effettua **parsing AST statico** dei router FastAPI in `environment/m3/rest/server/<domain>.py` (solo per i 32 domini `dev`), abbinando **`1.543 / 1.546` (`99,81%`)** query al proprio endpoint reale con firma `Query(...)`, flag `required` e query SQL sottostante (soli `3` endpoint non matchati: `2` in `genes`, `1` in `world`).

### S1.2 — Panoramica quantitativa del Dev-Set (`32` domini, `1.546` query, `1.991` argomenti GT)

- **Lunghezza delle query (parole)**: `min = 4`, `mediana = 14`, `p90 = 22`, `max = 46`.
- **Media argomenti GT per query**: **`1,288`** (`1.991` argomenti su `1.546` query).
- **Flag `required` sugli endpoint FastAPI chiamati**: **`1.985 / 1.988` (`99,85%`) `required`**, solo **`3` (`0,15%`) `optional`**.
- **Feature lessicali delle query**:
  - Presenza di cifre numeriche: **`792 / 1.546` (`51,23%`)**
  - Presenza di virgolette (`'...'` / `"..."`): **`281 / 1.546` (`18,18%`)**
  - Espressioni di confronto (`more than`, `less than`, `over`, `under`, `at least`, `before`, `after`, ecc.): **`190 / 1.546` (`12,29%`)**
  - Negazioni (`not`, `except`, `without`, `never`, ecc.): **`75 / 1.546` (`4,85%`)**
  - Espressioni di range esplicite (`between X and Y`, `from X to Y`): **`59 / 1.546` (`3,82%`)**; coppie di parametri range nel GT (`start/end`, `min/max`): **`74` query (`4,79%`)**; coppie numerate (`city1/city2`, `id1/id2`): **`40` query (`2,59%`)**.

#### Tabella S1.1 — Distribuzione del numero di parametri GT per query

| # Argomenti GT nella chiamata | Query (`dev`) | % |
| :---: | ---: | ---: |
| **0** | 290 | 18,76% |
| **1** | 724 | 46,83% |
| **2** | 374 | 24,19% |
| **3** | 120 | 7,76% |
| **4** | 31 | 2,01% |
| **5** | 7 | 0,45% |
| **Totale** | **1.546** | **100,00%** |

> **Implicazione per il sistema integrato (Matilde — `hybrid_shortlister.py`)**: poiché il `99,85%` dei parametri API è obbligatorio e quasi un quinto delle query (`18,76%`) ha `0` parametri (mentre il `71,0%` ne ha `1` o `2`), conoscere con affidabilità *quanti* e *quali tipi* di parametri compaiono nella query è un segnale discriminativo molto forte per penalizzare API con parametri `required` non supportati dalla domanda.

---

### S1.3 — Analisi delle operazioni (`operation`)

Confrontando il solo nome `operation_id` con la vera query **SQL** dell'endpoint, è emerso che il nome funzione da solo è spesso fuorviante (es. `get_sum_round_trips` e `get_sum_weather_events_by_zip_event` usano `SUM(CASE WHEN ... THEN 1 ELSE 0 END)`, cioè un **`count`**, mentre `get_paper_count` e `get_distinct_author_count` non iniziano con `get_count_`). Derivare l'operazione GT direttamente dall'SQL è quindi molto più accurato.

#### Tabella S1.2 — Distribuzione delle operazioni SQL reali sul Dev-Set (`1.546` query)

| Operazione SQL reale | Mappatura nel contratto `ParsedQuery` | Query (`dev`) | % |
| :--- | :---: | ---: | ---: |
| `list` (lookup / elenco righe) | `list` | 554 | 35,83% |
| `count` (`COUNT(...)` o `SUM(CASE WHEN ... THEN 1 ELSE 0)`) | `count` | 409 | 26,46% |
| `max` (`MAX(...)` o `ORDER BY ... DESC LIMIT 1`) | `max` | 277 | 17,92% |
| `percentage_ratio` (`* 100`, divisioni/rapporti/differenze %) | `other` | 127 | 8,21% |
| `avg` (`AVG(...)` o media esplicita) | `avg` | 87 | 5,63% |
| `min` (`MIN(...)` o `ORDER BY ... ASC LIMIT 1`) | `min` | 49 | 3,17% |
| `sum` (`SUM(colonna)`) | `sum` | 40 | 2,59% |
| `unknown_no_ep` (endpoint non presente nel file server) | *(esclusi / fallback `op_id`)* | 3 | 0,19% |
| **Totale** | | **1.546** | **100,00%** |

**Evidenze chiave sulle operazioni (per giustificare `LLMQueryParser` vs sole regole)**:
- **Percentuali e rapporti sono frequenti (`8,21%`, `127` query)**: quasi 1 query su 12 chiede una percentuale/rapporto/differenza percentuale e va mappata esplicitamente su `other` nel contratto a 7 classi (`avg | count | sum | min | max | list | other`).
- **Ambiguità lessicale di `"How many ..."`**: su `514` query con phrasing da conteggio (`how many` / `number of`), `396` sono effettivamente `count`, ma **`22` sono `sum`** (es. *"How many wheels do the long cars have?"* → `SUM(wheels)`; *"How many units of item 7 have been sold?"* → `SUM(units)`; *"How many goals/wins/followers?"*) e **`44` coinvolgono un superlativo `max`** (es. *"For the team with the most postseason shutouts, how many points..."*). Le sole keyword di `S3` sbagliano questi casi per costruzione, mentre l'LLM in `S4` può disambiguare tra *conteggio di entità* (`count`) e *somma di una quantità aggregata* (`sum`).

---

### S1.4 — Analisi dei tipi di parametro (`str` nei JSON vs schemi reali FastAPI)

**Scoperta metodologica critica**: il **`100%` (`1.991 / 1.991`)** dei valori negli `arguments` dei file `data/train/.../output/*.json` è serializzato come stringa Python (`str`), anche quando il server FastAPI dichiara il parametro come `int` o `float` (es. `{"train_id": "1", "wheels": "2"}` per `train_id: int, wheels: int`). Usare `type(val)` dai JSON di output come ground truth avrebbe invalidato completamente la metrica `param_type_accuracy_pct`.

Il ground truth dei tipi va quindi estratto dagli schemi reali FastAPI (`environment/m3/rest/server/*.py`), dove la distribuzione effettiva su `1.991` parametri è:
- **`int`**: **`992` (`49,82%`)**
- **`str`**: **`910` (`45,71%`)**
- **`float`**: **`84` (`4,22%`)**
- **`bool`**: **`0` (`0,00%`)** *(nessun parametro FastAPI usa il tipo Python `bool` nativo)*
- `unknown` (i 3 endpoint mancanti): `5` (`0,25%`)

#### Tabella S1.3 — Matrice Forma del Valore × Tipo Dichiarato nello Schema FastAPI (`1.991` argomenti)

| Forma del valore GT | Totale | % | `int` (FastAPI) | `str` (FastAPI) | `float` (FastAPI) | `unknown` | Nota progettuale |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `str_int` (interi generici) | 792 | 39,78% | 716 (90,4%) | **20** (2,5%) | **54** (6,8%) | 2 | `20` codici/ID (`area_code="787"`, `stor_id="7066"`), `54` soglie/rating `float` |
| `str_single_word` | 330 | 16,57% | 0 | 328 | 0 | 2 | Sempre `str` |
| `str_year_int` (anni 1500–2099) | 326 | 16,37% | 276 (84,7%) | **49** (15,0%) | 1 (0,3%) | 0 | `15%` degli anni sono tipizzati `str` (es. `bike_share_1`, `food_inspection`) |
| `str_multi_word` | 322 | 16,17% | 0 | 321 | 0 | 1 | Sempre `str` |
| `str_sql_wildcard` (`%...%`) | 61 | 3,06% | 0 | 61 | 0 | 0 | Sempre `str`; nello scorer va confrontato strippando `%` |
| `str_short_code` (≤3 lettere maiusc.) | 61 | 3,06% | 0 | 61 | 0 | 0 | Codici `COL`, `USA`, `CA`, `BOS`, ecc. |
| `str_date` (`YYYY-MM-DD`, ecc.) | 42 | 2,11% | 0 | 42 | 0 | 0 | Date sempre `str` |
| `str_float` (con punto decimale) | 29 | 1,46% | 0 | 0 | **29 (100%)** | 0 | Decimali espliciti sempre `float` |
| `str_bool_like` (`Yes/No/true/F`) | 28 | 1,41% | 0 | **28 (100%)** | 0 | 0 | Booleani modellati come `str` (`Yes`/`No`/`true`/`TRUE`) o `int` (`0`/`1`); attenzione: `F` = Female/Forward/Finals |

> **Implicazione diretta per la metrica in `S2` (e per il paper)**: su `1.986` parametri con schema noto, esistono **`124` casi (`6,2%`) di ambiguità intrinseca non risolvibile dalla sola query** (`49` anni tipizzati `str`, `20` codici numerici tipizzati `str`, `55` interi passati a parametri `float`). Pertanto, in `S2` riporteremo sempre **entrambe** le metriche:
> 1. `param_type_accuracy_strict`: match esatto sul tipo dichiarato in FastAPI;
> 2. `param_type_accuracy_tolerant`: considera compatibili `int ↔ float` (un numero intero è un `float` valido) e `int ↔ str` su anni/codici numerici (es. `area_code`, `year`), nonché `bool` con flag booleani (`Yes`/`No`/`true`/`false`/`0`/`1`).

---

### S1.5 — Grounding dei valori GT nel testo della query (Tetto Teorico Query-Only)

Per stabilire un'aspettativa scientificamente realistica per il Gate Go/No-Go (~95%), abbiamo misurato quanto spesso ogni valore GT (`1.991` argomenti) è effettivamente rintracciabile nella domanda in linguaggio naturale.

#### Tabella S1.4 — Livello di grounding dei `1.991` parametri GT nel testo della query

| Categoria di grounding | Argomenti | % | Significato / Esempi reali dal Dev-Set |
| :--- | ---: | ---: | :--- |
| `exact_cs` | 1.440 | 72,33% | Sottostringa identica (case-sensitive) nella query |
| `exact_ci` | 136 | 6,83% | Match esatto case-insensitive (`"Post Office"` vs `"post office"`) |
| `partial_token_overlap` | 89 | 4,47% | Overlap parziale di token / forma flessa (`"Rain"` vs `"rainy"`) |
| `wildcard_stripped` | 32 | 1,61% | Match dopo rimozione di `%` SQL (`"%INFN%"`, `"%2012%"`, `"ANN%"`) |
| `word_number_eq` | 25 | 1,26% | Numeri scritti a parole (`"five"`→`5`, `"first"`→`1`, `"zero"`→`0`, `"twice"`→`2`) |
| `numeric_eq` | 18 | 0,90% | Equivalenza formato numerico (`"2,000"`→`2000`) |
| `punct_norm_eq` | 17 | 0,85% | Match dopo normalizzazione punteggiatura/spazi |
| **Subtotale esplicito / derivabile dal testo** | **1.757** | **88,25%** | **Parametri realmente presenti nella domanda** |
| **`ungrounded_implicit`** | **234** | **11,75%** | **Valori impliciti / specifici dello schema DB** (vedi tassonomia sotto) |
| **Totale** | **1.991** | **100,00%** | |

**Tassonomia dei `234` casi `ungrounded_implicit` (`11,75%`) — esempi concreti dal Dev-Set**:
1. **Flag booleani/binari impliciti nel verbo/aggettivo**: *"implement daylight savings"* → `daylight_savings="Yes"`; *"needs to be compiled"* → `was_compiled="1"`; *"not on contract"* → `contract="0"`; *"has been credited"* → `credited="true"`; *"optional ingredient"* → `optional="TRUE"`.
2. **Codici/abbreviazioni o mapping geografico/di dominio**: *"female"/"women"* → `gender="F"`; *"American"* → `country="USA"`; *"French"* → `country="France"`; *"forward position"* → `pos="F"`; *"Mountain View"* → `zip_code="94041"`; *"third quarter"* → `month1="7", month2="8", month3="9"`.
3. **`limit=1` implicito nei superlativi**: *"heaviest car"* → `limit="1"`; *"most cited word"* → `limit="1"`.
4. **Valori sentinella del database**: *"roof open"* → `roof="none"` (`trains`); *"preprint or not published"* → `year="0", conference_id="0", journal_id="0"` (`authors`); *"valid Journal ID"* → `journal_id2="-1"` (`authors`).

> **Conclusione metodologica fondamentale per il paper**: un parser *query-only* (indipendente dal catalogo DB) ha un **tetto teorico strutturale intorno a `~88–90%`** sulla recall grezza di tutti i `1.991` parametri GT, perché ~`11,75%` dei parametri sono codifiche/sentinelle specifiche del database che possono essere risolte solo quando il modello vede lo schema del tool (in fase di `tool_call`). Per una valutazione onesta e diagnostica, in `S2` misureremo **separatamente**:
> - **`param_value_recall_all`**: su tutti i `1.991` argomenti GT (mostra l'impatto reale sul benchmark);
> - **`param_value_recall_explicit`**: sul sottoinsieme esplicito/derivabile dal testo (`1.757` argomenti, dove il tetto teorico è `100%` e il target `~95%` misura fedelmente la qualità intrinseca del Query Parser).

### S1.6 — Sintesi delle scelte progettuali sbloccate da S1

| Scoperta EDA (`S1`) | Decisione ingegneristica concreta per `S2`–`S5` |
| :--- | :--- |
| `100%` dei valori GT in `output/*.json` sono `str` | Estrarre il tipo GT dagli schemi FastAPI in `environment/m3/rest/server/*.py` |
| `6,2%` ambiguità intrinseca `int` vs `str`/`float` negli schemi | Doppia metrica in `eval_query_parser.py`: `type_strict` e `type_tolerant` |
| `11,75%` parametri `ungrounded_implicit` (codici DB/sentinelle) | Doppia metrica in `eval_query_parser.py`: `param_recall_all` e `param_recall_explicit` |
| `8,21%` query sono percentuali/rapporti | Mappare esplicitamente percentuali/rapporti su `operation="other"` sia nel GT sia nel prompt `S4` |
| `operation_id` spesso fuorviante rispetto all'SQL | Derivare l'operazione GT dall'SQL reale dei router FastAPI (validata su mini gold-set manuale) |
| Solo `18,2%` virgolette; `22` `"How many"` sono `sum` | `RuleBasedQueryParser` (`S3`) come baseline leggera; `LLMQueryParser` + post-processing (`S4`) necessario per entità non virgolettate e disambiguazione `count`/`sum` |
| `61` argomenti con wildcard SQL `%...%` + numeri a parole (`25`) | Normalizzazione nel matcher di `eval_query_parser.py` (strip `%`, case-insensitive, equivalenza numerica e numeri a parole) |

---

## Step S2 — Contratto Pydantic, Scheletro `query_parser.py` e Valutatore Standalone

**Stato**: `DONE` · **Checkpoint Git**: tag `qp-s2` (`feat/query-parser`) · **Data**: `2026-12-26`  
**Artefatti creati**: `agents/custom/__init__.py`, `agents/custom/query_parser.py`, `scripts/eval_query_parser.py`, `scripts/gold_query_parser_dev.json` (versionato, 64 query `dev`), `output/dev_gt_index.json` (cache locale gitignored).

### S2.1 — Architettura del modulo `agents/custom/query_parser.py`

Il modulo implementa in forma tipizzata e difensiva il contratto condiviso definito in `docs/execution_plan_task2.md` (Sezione 3):

- **Modelli Pydantic v2 (`extra="forbid"`)**:
  - `ParsedParam(hint: str, value: bool | int | float | str, type: Literal["int", "float", "str", "bool"])` con pulizia automatica degli spazi e rifiuto di `hint` o stringhe `value` vuote.
  - `ParsedQuery(operation: Literal["avg", "count", "sum", "min", "max", "list", "other"], target_output: list[str], params: list[ParsedParam])` con deduplicazione case-insensitive di `target_output` ed export diretto dello schema JSON strict (`ParsedQuery.json_schema_strict()`) pronto per il constrained decoding GBNF di `llama-server` in `S4`.
- **Classe base `QueryParser(ABC)`**:
  - Firma pubblica immutabile `.parse(query: str) -> dict | None` + `.parse_with_meta(query)` per strumentazione di latenza, cache hit/miss ed errori senza sporcare il contratto condiviso.
  - **Fallback difensivo verificato**: `enabled=False`, query vuote, eccezioni runtime/timeout o `ValidationError` Pydantic restituiscono sempre `None` registrando un `logger.warning`, senza mai bloccare i moduli a valle.
  - **Caching deterministico su disco**: indicizzato da `sha256(cache_namespace + "\0" + query)` con scrittura atomica (`.tmp` → replace) e supporto context manager (`with create_query_parser(...) as qp:`), così Riccardo e Matilde potranno riusare gli output pre-calcolati sul Dev-Set a latenza ~0 ms.
- **Stub & Factory**: `NullQueryParser` (`backend="none"` / modalità `off` per ablation), `EmptyQueryParser` (`backend="empty"`, output valido minimale per dry-run), e `create_query_parser(backend, **kwargs)` pronto a registrare `rule_based` (`S3`), `llm` e `hybrid` (`S4`).
- **Nota dipendenze**: `agents/__init__.py` importa `MCPToolWrapper` (che richiede `mcp`); installato `mcp 2.4.1` in `.venv` così `agents.custom.query_parser` è importabile senza modificare file condivisi della repo.

### S2.2 — Valutatore standalone (`scripts/eval_query_parser.py`) e definizione delle metriche

Per velocizzare drasticamente tutte le iterazioni `S2`–`S5`, lo script costruisce una sola volta l'indice compatto `output/dev_gt_index.json` (v3, `1.546` query `dev`, streaming sui file da GB in `66 s`; `holdout` bloccato a codice), permettendo poi valutazioni complete su tutto il Dev-Set in **`~0,02 s` (`~80k query/s` sui parser deterministici)**.

#### Raffinamento del classificatore SQL GT (`classify_gt_operation`, v3)
Ispezionando gli edge case SQL emersi in `S1`, abbiamo raffinato la derivazione automatica di `gt_operation` rispetto a `S1` con 4 correzioni mirate:
1. Riconoscimento di subquery estreme `WHERE col = (SELECT MAX/MIN(...))` e `IN (SELECT MAX/MIN(...))` come `max`/`min` (invece di `list`).
2. Estensione di `ORDER BY ... DESC/ASC LIMIT N` e `LIMIT ?` (top-K / bottom-K, non solo `LIMIT 1`) a `max`/`min`.
3. Riconoscimento di differenze tra aggregazioni (`SUM(...) - SUM(...)`, `COUNT(...) - COUNT(...)`, `AS DIFF`) come `other`.
4. Rimozione del falso positivo sulla sottostringa `"percent"` nei nomi colonna (es. `get_coin_min_percent_change_1h` è `min`, non `other`).

#### Tabella S2.1 — Distribuzione finale delle operazioni GT (v3) su `dev` e `dev_ablation`

| Operazione GT (`ParsedQuery`) | `dev` (`n=1.546`) | % `dev` | `dev_ablation` (`n=222`) | % `dev_ablation` |
| :--- | ---: | ---: | ---: | ---: |
| `list` | 457 | 29,56% | 74 | 33,33% |
| `count` | 403 | 26,07% | 62 | 27,93% |
| `max` | 352 | 22,77% | 46 | 20,72% |
| `other` *(percentuali, rapporti, differenze)* | 148 | 9,57% | 11 | 4,95% |
| `avg` | 87 | 5,63% | 12 | 5,41% |
| `min` | 63 | 4,07% | 7 | 3,15% |
| `sum` | 36 | 2,33% | 10 | 4,50% |
| **Totale** | **1.546** | **100,00%** | **222** | **100,00%** |

#### Audit di affidabilità su mini gold-set manuale (`scripts/gold_query_parser_dev.json`)
Per verificare che l'etichetta automatica `gt_operation` non introduca rumore sistematico, abbiamo campionato in modo stratificato **64 query del Dev-Set** (`2` per ciascuno dei `32` domini `dev`, seed fisso `42`, privilegiando operazioni distinte nello stesso dominio) e le abbiamo annotate manualmente rispetto al contratto semantico:
- **Accordo `SQL-GT` vs annotazione manuale**: **`61 / 64 = 95,31%`** (`10 / 12 = 83,33%` sul sottoinsieme `dev_ablation`).
- **Analisi dei soli `3` disaccordi (tutti intrinseci, non errori del classificatore)**:
  1. `citeseer` (`4ee813c5e32d-c8fb393c5a27`): query doppia che chiede contemporaneamente il paper *più* citato e il *meno* citato (`gold=other`, `sql=min`).
  2. `hockey` (`308738b8195d-78820413207f`): *"position of the 9th oldest hockey player"* → *oldest* equivale semanticamente a `max` età, ma in SQL è implementato come `ORDER BY birthDate ASC` (`min`).
  3. `shakespeare` (`ac8f8d8803cd-47eabaa52d2f`): *"How many paragraphs..."* (`gold=count`), ma l'endpoint calcola il numero di paragrafi tramite `MAX(ParagraphNum)` (`sql=max`).

> **Conclusione metodologica per il paper**: un accordo del **`95,31%`** sul campione stratificato completo dei 32 domini dimostra che il valutatore automatico SQL-based è affidabile per guidare lo sviluppo su tutte le `1.546` query del Dev-Set, e che i ~`4–5%` di disaccordo residuo rappresentano un limite intrinseco di dualità tra formulazione linguistica e implementazione SQL (es. *oldest* ↔ `MIN(birthDate)`).

#### Definizione delle metriche e matching dei parametri
- **Matching valori 1-a-1 (greedy per priorità decrescente)**: impedisce doppi conteggi su parametri con valori identici (es. `month=1, day=1`), con 5 livelli: `(5)` match esatto case-insensitive → `(4)` match dopo strip wildcard SQL `%` su GT → `(3)` equivalenza numerica (inclusi separatori migliaia `"2,000"`, numeri a parole `"zero".."ten"`/`"first".."tenth"` e date `YYYY/M/D` ↔ `YYYY-MM-DD`) → `(2)` normalizzazione punteggiatura/spazi (lunghezza ≥ 2) → `(1)` sinonimi booleani espliciti (`bool` ↔ `true`/`false`/`yes`/`no`/`1`/`0`).
- **Metriche tracciate**:
  1. `non_null_pct` e `schema_validity_pct`;
  2. `operation_accuracy_pct` (su SQL-GT + `parser_gold_op_accuracy_pct` sulle 64 query gold);
  3. `param_value_recall_explicit_pct` (sui `1.757` argomenti GT espliciti in `dev` / `249` in `dev_ablation`) e `param_value_recall_all_pct` (su tutti i `1.991` / `291` argomenti GT);
  4. `full_query_explicit_recall_pct` (% di query in cui *tutti* i parametri espliciti GT sono estratti);
  5. `param_value_precision_gt_pct` (matchati su GT / estratti) e `param_value_precision_grounded_pct` (ancorati nel testo della query / estratti — misura diretta anti-allucinazione);
  6. `param_type_accuracy_strict_pct` (match esatto su schema FastAPI) e `param_type_accuracy_tolerant_pct` (ammette `int ↔ float` su letterali interi, `int ↔ str` su anni/codici numerici, e `bool` su flag `Yes/No/true/false/0/1`);
  7. `arg_count_exact_match_pct`, `arg_count_mae`, `avg_latency_ms`, `p95_latency_ms` + dump JSON dei casi falliti per error analysis rapida.

### S2.3 — Esito dei Dry-Run end-to-end (`R00`)

#### Tabella S2.2 — Dry-run di verifica del valutatore (`EmptyQueryParser` e `NullQueryParser`)

| Configurazione | Split (`n`) | Non-Null% | Schema% | Op Acc% (SQL GT) | Op Acc% (Gold) | Param Rec% (Expl / All) | Full-Q Expl Rec% | ArgCnt Exact% | ArgCnt MAE | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `EmptyQueryParser` (`R00a`) | `dev` (1.546) | 100,0 | 100,0 | 9,57 | 12,50 (8/64) | 0,0 / 0,0 | 25,68 | 18,76 | 1,288 | 0,004 |
| `NullQueryParser` (`R00b`) | `dev` (1.546) | 0,0 | 0,0 | 0,00 | 0,00 (0/64) | 0,0 / 0,0 | 0,00 | 0,00 | 1,288 | 0,001 |
| `EmptyQueryParser` (`R00c`) | `dev_ablation` (222) | 100,0 | 100,0 | 4,95 | 0,00 (0/12) | 0,0 / 0,0 | 23,87 | 14,41 | 1,311 | 0,005 |

*Verifica coerenza dei numeri di floor*: `EmptyQueryParser` (che ritorna sempre `operation="other"` e `params=[]`) ottiene esattamente `9,57%` di `Op Acc` (quota di `other` in `dev`), `18,76%` di `ArgCnt Exact` (quota di query con `0` argomenti GT = `290/1.546`), e `25,68%` di `Full-Q Expl Rec` (`18,76%` query a 0 argomenti + `6,92%` query i cui soli argomenti GT sono tutti `ungrounded_implicit`). Tutti i controlli di fallback difensivo (eccezione, schema invalido, `enabled=False`) e persistenza cache su disco sono risultati superati al 100%.

---

## Step S3 — Baseline Deterministica (`RuleBasedQueryParser`)

> *Da compilare al termine di Step S3 (prima del commit `[S3]`).*
> Contenuti previsti: architettura regole/regex, tabella completa Run `R01` su `dev` (e `dev_ablation`), latenza media, principali categorie di errore che giustificano il passaggio all'LLM.

---

## Step S4 — `LLMQueryParser` (Structured Output + Few-Shot) e `HybridQueryParser`

> *Da compilare al termine di Step S4 (prima del commit `[S4]`).*
> Contenuti previsti: design del prompt `v1` e selezione degli esempi few-shot dal Dev-Set, constrained decoding `json_schema` su `llama-server`, regole di post-processing deterministico (grounding check, normalizzazione tipi, sanity fallback), meccanismo di caching su disco, confronto quantitativo `R01` vs `R02` (`LLM pure`) vs `R03` (`Hybrid`).

---

## Step S5 — Error Analysis Iterativa & Gate Decisionale Go / No-Go (~95%)

> *Da compilare al termine di Step S5 (prima del commit `[S5]`).*
> Contenuti previsti: tassonomia degli errori residui di `S4`, log delle iterazioni mirate (`v2`, `v3`), eventuale confronto `Qwen2.5-7B` vs `Qwen2.5-14B`, tabella comparativa finale di tutte le varianti, decisione formale `GO / PARTIAL_GO / NO_GO` con motivazione quantitativa.

---

## Step S6 — Integrazione nei 3 Punti della Pipeline (Ablation)

> *Da compilare al termine di Step S6 (se `GO` o `PARTIAL_GO`; altrimenti motivare lo skip).*
> Contenuti previsti: confronto sperimentale tra inserimento **a priori (pre-shortlisting)**, **post top-20 (reranking)** e **supporto in chiamata tool** su `Recall@K`, `ExactMatch` e `Accuracy` su `dev_ablation`, scelta della configurazione finale.

---

## Step S7 — Test Unitari, Consolidamento e Materiale Finale per Overleaf

> *Da compilare al termine di Step S7 (prima della PR su `dev`).*
> Contenuti previsti: copertura di `tests/unit/test_query_parser.py`, tabelle finali pronte per LaTeX, 2–3 casi qualitativi esemplificativi (successo e fallimento) pronti per il paper e le slide.
