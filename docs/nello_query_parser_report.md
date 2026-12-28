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
- **Step documentati**: `S0` (DONE), `S1` (DONE), `S2` (DONE), `S3` (DONE), `S4` (DONE), `S5` (DONE — **`PARTIAL_GO`**) — *prossimo aggiornamento previsto: fine `S6`*
- **Ultimo aggiornamento**: `2026-12-27`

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

**Stato**: `DONE` · **Checkpoint Git**: tag `qp-s3` (`feat/query-parser`) · **Data**: `2026-12-26`  
**Artefatti aggiornati**: `agents/custom/query_parser.py` (`RuleBasedQueryParser` + helper deterministici riutilizzabili in `S4`), `agents/custom/__init__.py`, `output/r01_rule_based_dev.json`, `output/r01_rule_based_ablation.json`.

### S3.1 — Architettura delle regole (domain-agnostic e riutilizzabile in `S4`)

Per ottenere una baseline deterministica equa e priva di overfitting verso singoli domini, `RuleBasedQueryParser` (`backend="rule_based"`, `rules_v1`) combina tre blocchi leggeri (zero chiamate LLM, latenza `< 0,1 ms`):
1. **Operazione (`detect_operation_rules`)**: cascata ordinata di pattern lessicali generali (`percentage/ratio/difference` → `other`; `average/mean` con disambiguazione `highest average` → `avg`/`max`; `how many/number of` con eccezione additiva esplicita → `count`/`sum`; `sum of/total <quantity>` → `sum`; superlativi e `top N`/`bottom N` → `max`/`min`, con `max+min` combinati → `other`; verbi di retrieval → `list`).
2. **Estrazione parametri ordinata per span non sovrapposti**: URL → stringhe tra apici doppi/singoli → date numeriche → range stagione (`2000-2001`) → numeri interi/decimali (inclusi separatori migliaia) → ordinali numerici (`9th`, `185th`) → numeri a parole in contesti quantitativi (`top five`, `first episode`, `twice`) → codici brevi maiuscoli (`CA`, `USA`, `BOS`, `INFN`).
3. **Inferenza tipi (`infer_scalar_type_and_value`) e `hint` contestuale**: conversione deterministica in `int`/`float`/`bool`/`str` (preservando codici con zero iniziale come `str`), progettata per essere riusata direttamente nel post-processing di `HybridQueryParser` (`S4`).

*Nota di verifica qualitativa*: l'ispezione degli errori della prima esecuzione ha rilevato un bug banale nella regex dei numeri (`_NUMBER_RE`), il cui lookahead negativo escludeva i numeri seguiti dal punto fermo di fine frase (es. `area code 636.`, `zip code 38015.`). La correzione del lookahead (`(?!\.\d)`) ha portato la `Param Recall (explicit)` da `57,88%` a **`63,01%`** (`+5,13 pp`), garantendo una baseline deterministica corretta e leale nel confronto con l'LLM.

### S3.2 — Risultati quantitativi Run `R01` (`dev` e `dev_ablation`)

#### Tabella S3.1 — Benchmark `RuleBasedQueryParser` (`R01`, `rules_v1`)

| Run ID | Split (`n`) | Schema% | Op Acc% (SQL GT) | Op Acc% (Gold) | Param Rec% (Expl / All) | Full-Q Expl Rec% | Param Prec% (GT / Grd) | Type% (Strict / Tol) | ArgCnt Exact% (MAE) | Latency avg / p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`R01a`** | `dev` (1.546) | 100,0 | **83,96** | **85,94** (55/64) | **63,01** / 55,60 | 65,39 | 78,57 / **99,86** | 90,59 / **99,91** | 55,05 (0,565) | 0,058 / 0,102 |
| **`R01b`** | `dev_ablation` (222) | 100,0 | **77,48** | **83,33** (10/12) | **67,87** / 58,08 | 68,02 | 81,25 / **100,0** | 91,12 / **100,0** | 57,66 (0,527) | 0,074 / 0,135 |

Conteggi assoluti su `dev` (`R01a`): `op_correct = 1.298/1.546`; `gt_args_explicit_matched = 1.107/1.757`; `pred_params_total = 1.409` (`1.107` matchati su GT, `1.407` grounded nella query); `type_strict = 1.001/1.105`, `type_tolerant = 1.104/1.105` (1 solo errore di tipo tollerante su 1.105 parametri matchati!).

### S3.3 — Analisi diagnostica: dove le regole bastano e dove falliscono

#### Tabella S3.2 — Recall delle operazioni per classe (`R01a`, `dev`, `n=1.546`)

| Classe GT (SQL v3) | `n` | Recall `R01a` | Principali errori di confusione |
| :--- | ---: | ---: | :--- |
| `count` | 403 | **97,0%** (`391`) | Quasi perfetta con keyword (`list`: 5, `other`: 4) |
| `avg` | 87 | **96,6%** (`84`) | Quasi perfetta (`other`: 2, `count`: 1) |
| `list` | 457 | **86,7%** (`396`) | Confusa con `count` (`23`), `other` (`15`), `max` (`9`) |
| `other` | 148 | **81,1%** (`120`) | Confusa con `count` (`10`), `avg` (`9`) su rapporti/differenze implicite |
| `max` | 352 | **75,0%** (`264`) | **`54` casi confusi con `count`** (domande *"How many..."* con superlativo) |
| `min` | 63 | **57,1%** (`36`) | `10` confusi con `count`, `7` con `list`, `6` con `max` |
| `sum` | 36 | **19,4%** (`7`) | **`18/36` confusi con `count`** (*"How many wheels/units/goals/followers?"*) |

#### Tabella S3.3 — Recall sui parametri espliciti stratificata per forma del valore (`R01a`, `dev`, `n=1.757`)

| Forma valore GT (espliciti) | Match / Totale | Recall `R01a` | Mancati | Causa strutturale |
| :--- | ---: | ---: | ---: | :--- |
| `str_year_int` (anni) | 296 / 312 | **94,9%** | 16 | Estratti quasi tutti via regex |
| `str_float` (decimali) | 15 / 17 | **88,2%** | 2 | Estratti quasi tutti via regex |
| `str_int` (interi) | 531 / 650 | **81,7%** | 119 | Mancati soprattutto numeri a parole o formati composti |
| `str_short_code` (≤3 maiusc.) | 25 / 55 | **45,5%** | 30 | Codici a 1 lettera (`L`, `M`, `F`) o lowercase nella query |
| `str_multi_word` | 127 / 315 | **40,3%** | **188** | **Entità multi-parola non tra virgolette** (`Druid Hills`, `Post Office`) |
| `str_date` | 14 / 39 | **35,9%** | 25 | **Date testuali** (`August 29, 2013`, `February 2014`) |
| `str_sql_wildcard` | 18 / 58 | **31,0%** | 40 | Parole chiave non virgolettate (`optical properties`, `rain`) |
| `str_single_word` | 81 / 290 | **27,9%** | **209** | **Entità singole non tra virgolette** (`Alabama`, `Illinois`, `Camuy`, `Dating`) |
| `str_bool_like` | 0 / 21 | **0,0%** | 21 | Flag espressi in forma discorsiva |

#### Limiti chiave emersi (giustificazione empirica per Step `S4` — `LLMQueryParser` + `HybridQueryParser`)
1. **Entità stringa non virgolettate (`437` mancati tra `single_word`, `multi_word` e `wildcard`)**: è la causa dominante del crollo di `Param Recall (explicit)` al `63,01%` — una regex non può riconoscere nomi propri/categorie non virgolettati senza comprensione semantica (`Alabama`, `Lisa Murkowski`, `Druid Hills`, `Post Office`, `February 2014`).
2. **Disambiguazione semantica di `sum` (`19,4%`) e `max`/`min` nidificati**: distinguere *"How many wheels/units/goals?"* (`sum`) da *"How many cars/papers?"* (`count`) richiede comprensione del dominio della frase.
3. **Falsi positivi vs GT (`Precision vs GT = 78,57%`, pur con `99,86%` grounded)**: acronimi di schema/concetti (`CBSA`, `URL`), limiti discorsivi (`any two`, `pick 10`) o anni parte del testo della domanda vengono estratti indiscriminatamente dalle regex.
4. **Asset prezioso confermato per `S4`**: l'inferenza deterministica dei tipi (`99,91%` tolerant!) e il controllo di grounding (`99,86%`) funzionano già quasi alla perfezione → integrarli come **post-processing deterministico** sopra l'output dell'LLM in `HybridQueryParser` (`S4`) permetterà di combinare l'alta recall semantica dell'LLM con le garanzie di tipo e anti-allucinazione delle regole.

---

## Step S4 — `LLMQueryParser` (Structured Output + Few-Shot) e `HybridQueryParser`

**Stato**: `DONE` · **Checkpoint Git**: tag `qp-s4` (`feat/query-parser`) · **Data**: `2026-12-27`  
**Artefatti aggiornati**: `agents/custom/query_parser.py` (`PROMPT_REGISTRY["v1"]`, `LLMQueryParser`, `postprocess_parsed_query`, `HybridQueryParser`), `agents/custom/__init__.py`, `scripts/eval_query_parser.py` (flag CLI `--model`, `--base-url`, `--prompt-version`), `output/cache_qp_qwen7b_v1.json`, `output/r02_llm_v1_dev_ablation.json`, `output/r03_hybrid_v1_dev_ablation.json`.

### S4.1 — Design di `LLMQueryParser` (`v1`) e `HybridQueryParser`

1. **Prompt versionato `v1` (`PROMPT_REGISTRY["v1"]`)**:
   - Istruzioni di sistema rigorose sulle 7 classi di `operation` (`count` vs `sum` vs `avg` vs `max` vs `min` vs `list` vs `other` per percentuali/rapporti/differenze) e regole anti-allucinazione sui `params` (estrarre solo valori espliciti nella query, mai inserire il sostantivo `target_output` dentro `params`, mai inventare codici DB impliciti, `params=[]` su query senza filtri).
   - **8 esempi few-shot sintetici e domain-agnostic**: costruiti su domini generici esterni al benchmark (zero sovrapposizione con `dev_ablation`, `gold_query_parser_dev.json` o `holdout`) per coprire tutte le categorie strutturali emerse in `S1` (`count`, disambiguazione `sum` su *"How many total units"*, `avg` + float, `max` top-K con numero a parole, `min` a `0` parametri, `list` con range `from..to` + stringa virgolettata, `other` percentuale con data, `list` multi-output + entità multi-parola non virgolettata).
2. **Constrained decoding + fallback robusto**:
   - Invocazione OpenAI-compatibile su `llama-server` (`Qwen2.5-7B-Instruct`, `temperature=0.0`, `max_tokens=320`) con `response_format={"type": "json_schema", "json_schema": {"strict": True, ...}}` (grammatica GBNF nativa → **`100,0%` di schema validity**).
   - Fallback automatico a `json_object` + `_extract_first_json_object` + validazione Pydantic v2 nel caso il server non supporti `json_schema` strict; qualsiasi errore ritorna `None` in sicurezza.
3. **Caching deterministico condiviso (`output/cache_qp_qwen7b_v1.json`)**:
   - Chiave `sha256("llm:<model>:<prompt_version>\0<query>")` con salvataggio atomico ogni 25 query.
   - `HybridQueryParser` delega l'inferenza raw a `LLMQueryParser` condividendo la stessa cache su disco: questo permette di confrontare **a parità esatta di risposte LLM** `LLMQueryParser` (`R02`) vs `HybridQueryParser` (`R03`) in `0,03 s` senza duplicare chiamate GPU, e consentirà a Riccardo/Matilde di fare sweep rapidi a costo zero.
4. **Post-processing deterministico (`HybridQueryParser` — 4 guardrail)**:
   - **Normalizzazione scalare e tipi**: riusa `infer_scalar_type_and_value` di `S3` (`99,91%` tolerant) preservando date (`YYYY-MM-DD`, `YYYY-MM`) e stagioni (`2000-2001`) come `str`, e rimuovendo eventuali apici o wildcard `%` superflui.
   - **Grounding check anti-allucinazione (`is_value_grounded_in_query`)**: elimina qualsiasi parametro non ancorato alla frase (supportando substring CI, equivalenza numerica e numeri a parole, normalizzazione date/mesi testuali e punteggiatura).
   - **Filtro leak `target_output` + deduplica**: rimuove parametri stringa non virgolettati identici a un elemento di `target_output` ed elimina valori duplicati non ripetuti nella domanda.
   - **Sanity fallback conservativo su `operation`**: forza `other` su percentuali/rapporti espliciti (senza toccare superlativi come *"lowest percentage"*), e corregge `other` spurio solo se `detect_operation_rules` riconosce con alta confidenza `count` o `avg`.

### S4.2 — Confronto quantitativo su `dev_ablation` (`n=222`, 6 domini stratificati)

*Nota metodologica (workflow KISS)*: per iterare rapidamente a parità di split (`~5 min/run` su RTX 4050 vs `~30 min` su tutti i 32 domini `dev`), la valutazione `v1` (`R02` / `R03`) e le iterazioni di error analysis (`S5`) vengono condotte su **`dev_ablation` (`222` query, 2 Large / 2 Medium / 2 Small)**; la valutazione estesa su tutte le `1.546` query di `dev` (con relativa cache definitiva da condividere con il team) verrà eseguita una sola volta sulla versione vincente congelata al termine di `S5`.

#### Tabella S4.1 — Ablation `RuleBased` (`R01b`) vs `LLM pure` (`R02`) vs `Hybrid` (`R03`) su `dev_ablation` (`n=222`)

| Metrica | `R01b` (`RuleBased`) | `R02` (`LLM v1` pure) | `R03` (`Hybrid v1`) | Δ `R03` vs `R01b` | Δ `R03` vs `R02` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Schema Validity%** | 100,0% | **100,0%** | **100,0%** | 0,0 | 0,0 |
| **Op Accuracy% (SQL GT)** | 77,48% | 77,93% | **78,38%** | +0,90 pp | **+0,45 pp** |
| **Op Accuracy% (Gold, `n=12`)** | **83,33%** | 66,67% | 66,67% | -16,66 pp | 0,0 |
| **Param Recall% (Explicit GT)** | 67,87% | **79,52%** | 79,12% | **+11,25 pp** | -0,40 pp |
| **Param Recall% (All GT)** | 58,08% | **68,73%** | 68,04% | **+9,96 pp** | -0,69 pp |
| **Full-Query Expl Recall%** | 68,02% | **79,28%** | 78,83% | **+10,81 pp** | -0,45 pp |
| **Param Prec% (vs GT)** | **81,25%** | 59,70% | 61,88% | -19,37 pp | **+2,18 pp** |
| **Param Prec% (Grounded)** | **100,0%** | 95,82% | **99,38%** | -0,62 pp | **+3,56 pp** |
| **Param Type% (Strict)** | 91,12% | 90,00% | **91,41%** | +0,29 pp | **+1,41 pp** |
| **Param Type% (Tolerant)** | **100,0%** | **100,0%** | **100,0%** | 0,0 | 0,0 |
| **Arg Count Exact% (MAE)** | 57,66% (`0,527`) | 58,11% (`0,514`) | **60,81%** (**`0,473`**) | **+3,15 pp** (`-0,054`) | **+2,70 pp** (`-0,041`) |
| **Avg Latency (ms)** | 0,074 | 1.362,2 *(cold GPU)* | **0,085** *(cached)* | — | — |

Conteggi assoluti su `dev_ablation` (`n=222`):
- `R02` (`LLM v1`): `op_correct = 173/222`; `gt_explicit_matched = 198/249`; `pred_params = 335` (`200` matchati su GT, `321` grounded → `14` allucinazioni); `type_strict = 180/200`, `type_tolerant = 200/200`.
- `R03` (`Hybrid v1`): `op_correct = 174/222`; `gt_explicit_matched = 197/249` (perde 1 solo match a fronte di `15` falsi positivi rimossi!); `pred_params = 320` (`198` matchati su GT, `318` grounded → solo `2` non grounded); `type_strict = 181/198`, `type_tolerant = 198/198`.

#### Tabella S4.2 — Prestazioni per dominio di `R03` (`Hybrid v1`, `dev_ablation`)

| Dominio (`dev_ablation`) | Taglia | Query | Op Accuracy% | Param Recall% (Explicit) | Nota diagnostica |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `shakespeare` | Medium | 35 | 80,0% | **91,2%** | Quasi al target già su `v1` |
| `hockey` | Large | 90 | 70,0% | **85,7%** | `Op` penalizzata da colonne pre-aggregate (`SELECT W` = `list`) |
| `food_inspection` | Medium | 23 | **87,0%** | 79,2% | Disallineamenti codici (`California` vs `CA`, split `address/city`) |
| `computer_student` | Small | 28 | **89,3%** | 70,6% | Codici DB (`Year_8` vs `8`) + rumore nel GT (es. `16` vs `11`) |
| `music_tracker` | Small | 19 | **89,5%** | 68,6% | Entità/tag brevi e formati composti |
| `world_development_indicators` | Large | 27 | 77,8% | 65,8% | Nomi lunghi di indicatori / descrizioni |

### S4.3 — Evidenze diagnostiche chiave per il paper e per Step `S5`

1. **Impatto netto dei guardrail deterministici (`R03` vs `R02`)**: il post-processing deterministico migliora simultaneamente **5 metriche** — `Grounded Precision` (`+3,56 pp`, da `95,82%` a `99,38%`), `Precision vs GT` (`+2,18 pp`), `Type Strict` (`+1,41 pp`, `100%` tolerant), `Arg Count Exact` (`+2,70 pp`, `MAE -0,041`) e `Op Accuracy` (`+0,45 pp`) — al costo di 1 solo parametro esplicito (`-0,40 pp`).
2. **Doppia penalità strutturale da codici DB abbreviati e rumore GT (dato cruciale per la discussione)**: l'ispezione manuale degli errori di `R03` mostra che una quota rilevante di "errori" su Recall e Precision sono in realtà **estrazioni semanticamente corrette** che non coincidono letteralmente con la codifica interna del database:
   - `"eighth year"` → `Hybrid` estrae `8`, ma il GT richiede `"Year_8"` (`computer_student`);
   - `"California"` → `Hybrid` estrae `"California"`, ma il GT richiede `"CA"` (`food_inspection`);
   - `"forward"` / `"goalie"` → `Hybrid` estrae `"forward"` / `"goalie"`, ma il GT richiede `"F"` / `"G"` (`hockey`);
   - `"1825 POST St #223, San Francisco"` → `Hybrid` estrae 1 indirizzo completo, il GT spezza in `address` + `city`;
   - **Rumore intrinseco nel GT di VAKRA (`computer_student`)**: in almeno 3 query ispezionate il GT contiene un valore diverso da quello nella domanda (es. *"course no.16 or course no.18"* con GT `course_id1="11"`, o *"student with ID 376"* con GT `advisor_id="141"` già risolto via join).
3. **Tre difetti reali del prompt `v1` da risolvere in Step `S5` (`v2`)**:
   - **Sovra-uso di `operation="other"`** su query `list` / yes-no (`11` errori in `dev_ablation`, es. *"Is the teacher who teaches course no.9 a faculty member?"* → `other` invece di `list`).
   - **Estrazione di nomi generici di entità/ruolo** (`"advisor"`, `"professor"`) nei `params`, che abbassa `Precision vs GT` (`61,88%`).
   - **Classe `sum` (`0/10` in `dev_ablation`)**: `v1` predice `count` su `7/10` query di somma (es. *"How many goals/wins/minutes..."*). In `S5` affineremo prompt e analisi quantitativa di tutte le categorie di errore prima del Gate Go/No-Go.

---

## Step S5 — Error Analysis Iterativa & Gate Decisionale Go / No-Go (~95%)

**Stato**: `DONE` · **Decisione Gate**: **`PARTIAL_GO`** · **Checkpoint Git**: tag `qp-s5` (`feat/query-parser`) · **Data**: `2026-12-27`  
**Artefatti aggiornati**: `agents/custom/query_parser.py` (`PROMPT_REGISTRY["v2"]`, `PROMPT_REGISTRY["v3"]`, `DEFAULT_PROMPT_VERSION = "v3"`, guardrail `v2` in `postprocess_parsed_query`, sanitizzazione `value=""`), `output/cache_qp_qwen7b_v3.json` (**`1.546/1.546` query `dev` cached**), `output/r04..r09_*.json`.

### S5.1 — Tassonomia degli errori di `v1` (`R03`) e iterazioni disciplinate (`v2` → `v3`)

L'ispezione esaustiva di tutti i `48` errori di operazione, `52` parametri espliciti mancati e `122` parametri extra di `R03` (`Hybrid v1`, `dev_ablation`, `n=222`) ha distinto con chiarezza due categorie:
1. **Disallineamenti strutturali del DB/GT (non errori del parser)**: `21/52` (`40,4%`) dei parametri espliciti "mancati" erano in realtà già estratti correttamente a livello semantico ma con codifiche interne al DB (`8` vs `Year_8`, `California` vs `CA`, `forward`/`goalie` vs `F`/`G`, `King Henry` vs `%Henry%`), portando la recall semantica reale di `v1` già intorno all'`87,6%`. A ciò si sommano colonne già pre-aggregate in `hockey` (`SELECT W` = `list` vs *"How many games did X win?"*) e casi di rumore/risoluzione ID nel GT di `computer_student`.
2. **Difetti reali e generalizzabili (attaccati in 2 cicli disciplinati, senza overfitting)**:
   - **Guardrail `v2` (`R03b`, solo post-processing sulla cache `v1`, 0 chiamate GPU)**: (a) rimozione dei parametri meta/superlativi non virgolettati (`hint` in `{attribute, metric, statistic, sort_order, order_by}` o valori `"most"`, `"highest"`, `"least"`, ecc.); (b) rescue deterministico ad alta precisione delle stringhe esplicitamente virgolettate (`"..."` / `'...'`) dimenticate dall'LLM; (c) restringimento del trigger `percentage/ratio/proportion` al solo target della domanda (evitando falsi positivi su nomi di colonne come *"highest proportion of CO2"* o *"turnover ratio"*).
   - **Prompt `v2` (`R04`/`R05`)**: chiarita la definizione di `list` (anche lookup singolo e yes/no, mai `other`), la precedenza di `count` su *"How many..."* con superlativo annidato, lo split di `address, city`, e l'estrazione di indicatori nominati. Risultato: `list` balza al `91,9%`, `count` al `95,2%`, `Gold Op` all'`83,33%`, `Type Strict` al `92,54%`; tuttavia l'esempio `indicator` e la rimozione dell'esempio a `0` parametri e di `top 3 ... highest -> max` hanno introdotto `7` regressioni `max -> list` e `29` parametri extra (`Prec vs GT = 63,81%`).
   - **Prompt `v3` (`R06`/`R07` — configurazione finale congelata)**: 10 esempi sintetici domain-agnostic che combinano i guadagni di `v2` (`list` singolo/yes-no, `count` con superlativo annidato, split `address, city`, `limit` espliciti) con il ripristino dell'esempio a `0` parametri (`params: []`), dell'esempio `max` su lookup di attributo di entità superlativa + `top 3`, e la rimozione dell'istruzione `indicator` troppo larga. Aggiunta infine sanitizzazione di `value=""` in `LLMQueryParser._parse_impl` (`2/1.546` edge case → `100,0%` Schema Validity).

#### Tabella S5.1 — Progressione completa delle iterazioni su `dev_ablation` (`n=222`, `Qwen2.5-7B-Instruct`)

| Run | Variante / Prompt | Schema% | Op% (SQL GT) | Param Rec% (Expl / All) | Param Prec% (GT / Grd) | Param F1 *(Expl-GT)* | Type% (Strict / Tol) | ArgCnt Exact% (MAE) | Fallite (`/222`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `R01b` | `RuleBased` (`rules_v1`) | 100,0 | 77,48 | 67,87 / 58,08 | **81,25** / **100,0** | 73,96 | 91,12 / 100,0 | 57,66 (`0,527`) | — |
| `R02` | `LLM v1` (pure) | 100,0 | 77,93 | 79,52 / 68,73 | 59,70 / 95,82 | 68,20 | 90,00 / 100,0 | 58,11 (`0,514`) | 90 |
| `R03` | `Hybrid v1` (guard `v1`) | 100,0 | 78,38 | 79,12 / 68,04 | 61,88 / 99,38 | 69,44 | 91,41 / 100,0 | 60,81 (`0,473`) | 84 |
| `R03b` | `Hybrid v1` (guard `v2`) | 100,0 | 83,78 | 79,52 / 68,38 | 67,46 / 99,66 | 72,99 | 91,46 / 100,0 | 64,41 (`0,432`) | — |
| `R04` | `LLM v2` (pure) | 100,0 | 79,73 | 80,32 / **69,07** | 58,94 / 97,65 | 67,99 | **92,54** / 100,0 | 60,81 (`0,468`) | 80 |
| `R05` | `Hybrid v2` (guard `v2`) | 100,0 | 82,88 | **80,72** / **69,07** | 63,81 / **99,68** | 71,28 | **92,54** / 100,0 | 63,51 (`0,405`) | 75 |
| `R06` | `LLM v3` (pure) | 100,0 | 84,23 | 79,12 / 68,73 | 66,23 / 95,03 | 72,10 | 91,50 / 100,0 | **65,32** (`0,428`) | 81 |
| **`R07`** | **`Hybrid v3` (guard `v2`)** | **100,0** | **84,68** | **79,12** / 67,70 | **71,38** / **99,28** | **75,05** | **91,88** / **100,0** | **65,32** (**`0,401`**) | **74** |

> **Selezione del vincitore**: `HybridQueryParser v3` (`R07`) è la configurazione migliore su `dev_ablation` (miglior `Op Acc`, miglior `Prec vs GT` tra i parser LLM, miglior `Param F1 = 75,05%` superando finalmente la baseline deterministica anche in F1 con `+11,25 pp` di recall, miglior `ArgCnt Exact` e `MAE`, minimo numero di query fallite `74/222`) e viene congelata come `DEFAULT_PROMPT_VERSION = "v3"`.

---

### S5.2 — Valutazione finale su tutto il Dev-Set (`32` domini, `1.546` query) & Verifica Anti-Overfitting

La configurazione congelata `v3` è stata eseguita su tutte le **`1.546` query di `dev`** (`28m 47s` su RTX 4050 per le `1.324` query restanti; latenza media a freddo **`1.107 ms/query`**, **`0,042 ms/query`** da cache `output/cache_qp_qwen7b_v3.json`, copertura cache **`1.546/1.546 = 100%`**).

#### Tabella S5.2 — Benchmark completo su `dev` (`n=1.546`) e controllo di generalizzazione sui `26` domini unseen (`n=1.324`)

| Run | Parser & Split (`n`) | Schema% | Op% (SQL / Gold) | Param Rec% (Expl / All) | Full-Q Expl% | Param Prec% (GT / Grd) | Param F1 *(Expl-GT)* | Type% (Strict / Tol) | ArgCnt Exact% (MAE) | Latency (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `R00a` | `Empty` — `dev` (`1.546`) | 100,0 | 9,57 / 12,50 | 0,0 / 0,0 | 25,68 | N/A | 0,0 | N/A | 18,76 (`1,288`) | 0,004 |
| `R01a` | `RuleBased` — `dev` (`1.546`) | 100,0 | 83,96 / 85,94 | 63,01 / 55,60 | 65,39 | **78,57** / **99,86** | 69,93 | 90,59 / 99,91 | 55,05 (`0,565`) | 0,058 |
| `R08` | `LLM v3` — `dev` (`1.546`) | **100,0** | 87,39 / 85,94 | **82,19** / **73,13** | 83,38 | 68,13 / 96,30 | 74,50 | 92,63 / **99,93** | 67,85 (`0,395`) | 1.107 *(cold)* |
| **`R09`** | **`Hybrid v3` — `dev` (`1.546`)** | **100,0** | **87,97** / **85,94** | **82,19** / 72,63 | **83,44** | 73,18 / **99,85** | **77,42** | **92,78** / **99,93** | **71,22** (**`0,345`**) | **0,042** *(cached)* |
| `R09-unseen` | `Hybrid v3` — *26 domini `dev` mai usati in S5* (`1.324`) | 99,85* | **88,44** / — | **82,69** / **73,47** | **84,06** | **73,47** / **99,94** | **77,81** | **92,93** / **99,92** | **72,05** (**`0,335`**) | 0,042 *(cached)* |

*\*`R09-unseen` misurato prima del fix delle 2 query `value=""` (che porta anche gli unseen a `100,0%` Schema e `88,52%` Op Acc).*

> **Evidenza forte di zero overfitting (da evidenziare nel paper)**: sui **26 domini `dev` (`1.324` query) mai ispezionati durante il tuning `v2`→`v3`**, `HybridQueryParser v3` ottiene risultati **superiori** rispetto ai 6 domini di `dev_ablation` su tutte le metriche (`Op +3,8 pp`, `Rec Expl +3,6 pp`, `Prec GT +2,1 pp`, `Grounded Prec 99,94%`, `ArgCnt Exact +6,7 pp`). Questo conferma che le migliorie introdotte in `v3` sono genuinamente generali e non sovradattate a `dev_ablation`.

#### Tabella S5.3 — Salto di recall sui parametri espliciti per forma del valore: `R01a` (Regole) → `R09` (`Hybrid v3`, `dev` `n=1.546`)

| Forma valore GT (espliciti) | `n` | `R01a` (`RuleBased`) | **`R09` (`Hybrid v3`)** | Δ (`R09` vs `R01a`) |
| :--- | ---: | :---: | :---: | :---: |
| `str_single_word` | 290 | 27,9% | **75,5%** | **+47,6 pp** |
| `str_date` | 39 | 35,9% | **76,9%** | **+41,0 pp** |
| `str_multi_word` | 315 | 40,3% | **81,0%** | **+40,6 pp** |
| `str_sql_wildcard` | 58 | 31,0% | **55,2%** | **+24,1 pp** |
| `str_int` | 650 | 81,7% | **87,8%** | **+6,2 pp** |
| `str_float` | 17 | 88,2% | **94,1%** | **+5,9 pp** |
| `str_year_int` | 312 | 94,9% | **95,2%** | +0,3 pp |
| `str_bool_like` | 21 | 0,0% | 4,8% | +4,8 pp |
| `str_short_code` | 55 | 45,5% | 41,8% | -3,6 pp |

#### Tabella S5.4 — Recall per classe di operazione (`R09`, `dev` `n=1.546`) e dispersione per dominio

- **Operazioni (`R09`, `n=1.546`)**: `avg = 94,3%` (`82/87`), `count = 91,6%` (`369/403`), `max = 91,5%` (`322/352`), `list = 89,5%` (`409/457`) → sulle **4 classi principali (`88,0%` delle query)** l'accuratezza supera il **`90%`**! Più ostiche restano `min = 77,8%` (`49/63`), `other = 77,7%` (`115/148`) e `sum = 36,1%` (`13/36`, quasi raddoppiata rispetto al `19,4%` di `R01a`).
- **Migliori domini (`n≥10`)**: `cars` (`Op 90,0%`, **`Rec Expl 97,6%`**), `shakespeare` (`Op 88,6%`, **`Rec Expl 97,1%`**), `authors` (`Op 94,1%`, **`Rec Expl 95,7%`**), `university` (`Rec Expl 92,1%`), `student_loan` (`Op 93,2%`, `Rec Expl 92,1%`), `codebase_comments` (`Rec Expl 90,3%`).
- **Domini più ostici**: `bike_share_1` (`Rec Expl 56,9%`, ricco di date/trimestri scomposti in `month1/2/3` e codici CAP), `world_development_indicators` (`63,4%`, lunghi nomi ufficiali di indicatori con unità tra parentesi), `music_tracker` (`65,7%`), `olympics` (`68,4%`, ma **`Op 96,2%`**!).

---

### S5.3 — Gate Decisionale Go / No-Go: **`PARTIAL_GO`**

Applicando rigorosamente il criterio del piano (`target ~95%`) sui risultati finali di **`R09` (`HybridQueryParser v3`, `Qwen2.5-7B-Instruct`, `dev` `n=1.546`)**:

| Segnale estratto | Risultato `R09` (`dev` 1.546) | Giudizio vs target ~95% | Impiego consigliato in `S6` |
| :--- | :---: | :---: | :--- |
| **Conformità schema JSON (`ParsedQuery`)** | **`100,0%`** (`1.546/1.546`) | ✅ **Supera target** | Contratto pienamente sicuro |
| **Anti-allucinazione (`Grounded Precision`)** | **`99,85%`** (`99,94%` unseen) | ✅ **Supera target** | Nessun parametro inventato nel contesto LLM |
| **Tipo dei parametri (`Type Tolerant / Strict`)** | **`99,93%` / `92,78%`** | ✅ **Supera target** | Segnale affidabilissimo per matching di tipo |
| **Operazione (`operation`)** | **`87,97%`** (`90–94%` su 4 classi top) | 🟡 **Forte, sotto 95% su `sum`/`other`** | **Segnale soft** (boost moderato su `count`/`avg`/`max`/`list`, mai esclusione hard) |
| **Valori & conteggio parametri (`Rec Expl` / `Prec GT` / `ArgCnt`)** | **`82,19%`** (`72,63%` all) / `73,18%` / `71,22%` | 🟡 **Sotto 95% per codici DB & parametri impliciti** | **Penalità soft** su API con molti `required` assenti nella query (peso basso/tarabile in ablation); **mai filtro hard** (rischierebbe di scartare API con `11,75%` parametri impliciti!) |

**Motivazione formale di `PARTIAL_GO`**:
Il modulo **non** raggiunge un `95%` uniforme su tutte le metriche automatiche (`Param Recall All = 72,63%`, `Param Recall Explicit = 82,19%`, `Prec vs GT = 73,18%`, `Op Acc = 87,97%`), ma l'analisi dimostra che gran parte del gap residuo è **strutturale del benchmark** (`11,75%` parametri DB impliciti non presenti nella query, codici DB abbreviati `CA`/`F`/`Year_8`, filtri hardcoded nell'SQL e dualità SQL-inglese), mentre i segnali intrinseci del parser sono solidissimi (**`100%` schema, `99,93%` tipi, `99,85%` grounding, `+19,2 pp` recall su `RuleBased`, zero overfitting sui 26 domini unseen**).

Pertanto:
1. Procediamo a **Step `S6`** per misurare in ablation nei **3 punti della pipeline (`pre` / `post_top20` / `tool_call`)** se questi segnali *soft* aumentano effettivamente `Recall@K`, `ExactMatch` e `Accuracy` (con flag modulare che consente sempre `off` → `parsed_query=None` se il guadagno end-to-end risultasse nullo).
2. *(Opzionale con il team)*: il codice accetta già `--model Qwen2.5-14B-Instruct --base-url ...` per replicare `R09` sul `14B` della baseline appena disponibile sul PC di Alessio/Jacopo, confrontando `7B` vs `14B` a parità di prompt `v3`.

---

## Step S6 — Integrazione nei 3 Punti della Pipeline (Ablation)

**Stato**: `DONE` · **Configurazione Vincente**: **`pre+tool_call` (`alpha=0,40`)** · **Checkpoint Git**: tag `qp-s6` (`feat/query-parser`) · **Data**: `2026-12-27`  
**Artefatti aggiunti/aggiornati**: `agents/custom/query_parser.py` (`extract_tool_schema_info`, `infer_tool_operations`, `score_tools_with_parsed_query`, `score_tools_with_parsed_query_detailed`, `apply_parsed_query_rerank`, `format_parsed_query_for_prompt`, `INTEGRATION_MODES`), `agents/custom/__init__.py`, `scripts/eval_query_parser_integration.py`, `output/r10_s6_retrieval_hybrid_v3_dev.json`, `output/r10b_s6_retrieval_rules_dev.json`, `output/r11_s6_tool_call_dev_ablation.json`.

### S6.1 — Design degli helper di integrazione *soft* (zero leak SQL, contratto pronto per il team)

In coerenza con la decisione **`PARTIAL_GO`** di `S5` (mai filtri hard di esclusione, solo segnali *soft* normalizzati in `[0, 1]`), abbiamo implementato in `agents/custom/query_parser.py` funzioni riutilizzabili direttamente da Riccardo (`scorers.py`), Matilde (`hybrid_shortlister.py`) e Jacopo (`tool_executor.py`), usando **esclusivamente i metadati pubblici OpenAPI/MCP** (`name`, `description`, `inputSchema`) senza mai leggere SQL o database:
1. **`score_tools_with_parsed_query(tools, parsed_query) -> dict[str, float]`** (firma compatibile con `scorers.py`): combina 4 sotto-segnali in `[0, 1]` con pesi bilanciati (`0,40` operazione · `0,30` conteggio/penalità `required` · `0,15` compatibilità tipi tollerante · `0,15` overlap lessicale `hint`/`target_output`):
   - **Operazione (`infer_tool_operations`)**: deduce l'operazione semantica dell'API solo da `name` + `summary` OpenAPI (verificata offline contro SQL sui `3.372` endpoint `dev`: **`89,09%` exact / `93,36%` soft**).
   - **Penalità `required` asimmetrica**: punteggio `1,0` se `R <= P <= T`; penalità morbida `0,65` per `R = P + 1` (rispettando l'`11,75%` di parametri impliciti DB); penalità progressiva per `R >= P + 2` o eccesso di filtri.
   - **Tipi & overlap lessicale**: matching 1-a-1 tollerante (`99,93%` accuratezza tipi in `S5`) + overlap dei token `hint`/`target_output` con nomi e descrizioni dei parametri dell'API.
2. **`apply_parsed_query_rerank(tools, base_scores, parsed_query, mode=..., alpha=0.40)`**: implementa lo switch modulare `off | pre | post_top20 | tool_call | pre+tool_call` fondendo `(1 - alpha) * base_norm + alpha * qp_score`.
3. **`format_parsed_query_for_prompt(parsed_query)`**: genera un blocco compatto (`~86` token) non prescrittivo per il punto `tool_call` (*"soft guidance — always verify against tool schemas"*), oppure `""` se `parsed_query is None`.

### S6.2 — Punto 1 (`pre`) vs Punto 2 (`post_top20`): Retrieval Ablation su tutti i 32 domini `dev` (`1.546` query, `3.372` tool)

*Verifica di parità con il container Docker MCP*: il catalogo estratto staticamente da `environment/m3/rest/server/*.py` riproduce al **100,0%** (al decimo di punto) i numeri della baseline MCP live (`all-MiniLM-L6-v2`) documentati da Jacopo in `docs/riepilogo_setup_e_baseline.md`: `hockey` (`R@5=70,0%`, `R@20=90,0%`), `shakespeare` (`54,3%` / `85,7%`), `music_tracker` (`47,4%` / `63,2%`), `computer_student` (`R@20=78,6%`), `mondial_geo` (`R@20=100,0%`).

#### Tabella S6.1 — Ablation di Retrieval su tutto il Dev-Set (`dev`, `n=1.546`, `32` domini)

| Configurazione (`R10` / `R10b`) | Parser | MRR | Mean / Med Rank | R@1% | R@3% | R@5% | R@10% | R@20% *(miss)* | R@30% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`off`** *(baseline `all-MiniLM-L6-v2`)* | — | 0,5906 | 6,39 / 2 | 45,15 | 67,27 | 75,81 | 86,03 | 92,63 (`114`) | 95,08 |
| `post_top20` (`a=0,15`) | `Hybrid v3` | 0,6167 | — / — | 48,32 | 69,79 | 78,40 | 87,58 | 92,63 (`114`) | 95,08 |
| `post_top20` (`a=0,40`) | `Hybrid v3` | 0,6539 | 5,66 / 1 | 52,46 | 74,06 | 82,73 | 90,17 | 92,63 (`114`) | 95,08 |
| `post_top20` (`a=0,50`) | `Hybrid v3` | 0,6658 | 5,51 / 1 | 53,49 | 75,81 | 84,41 | 90,56 | 92,63 (`114`) | 95,08 |
| `pre` (`a=0,25`, picco MRR) | `RuleBased` | 0,6590 | — / — | 52,26 | 75,94 | 82,99 | 90,56 | 95,41 (`71`) | 97,35 |
| `pre` (`a=0,40`) | `RuleBased` | 0,6473 | — / — | 50,65 | 74,64 | 82,47 | 91,40 | 96,31 (`57`) | 97,93 |
| `pre` (`a=0,15`) | `Hybrid v3` | 0,6517 | 4,85 / 1 | 51,81 | 74,19 | 82,73 | 90,43 | 94,50 (`85`) | 96,51 |
| `pre` (`a=0,30`) | `Hybrid v3` | 0,6847 | 3,88 / 1 | 55,37 | 77,94 | 86,16 | 92,50 | 96,18 (`59`) | 97,99 |
| **`pre` (`a=0,40`, default)** | **`Hybrid v3`** | **0,6905** | **3,62 / 1** | **56,14** | **78,40** | **86,55** | 92,30 | **97,02** (**`46`**) | 98,32 |
| **`pre` (`a=0,45`, picco MRR)** | **`Hybrid v3`** | **0,6916** | **3,59 / 1** | **56,60** | 77,36 | 85,96 | **92,63** | **97,02** (**`46`**) | **98,38** |
| `pre` (`a=0,50`, inizio calo) | `Hybrid v3` | 0,6873 | — / — | 56,21 | 77,17 | 85,06 | 92,37 | 96,70 (`51`) | 98,19 |

*Nota sui `46` miss residui a `R@20`*: `3` sono dovuti a `operation_id` troncati sotto i 64 caratteri nei file server di `genes`/`world` (irraggiungibili per qualunque shortlister), quindi sulle `1.543` query raggiungibili `pre` raggiunge **`1.500 / 1.543 = 97,21%` di `Recall@20`**.

#### Tabella S6.2 — Ablation dei 4 sotto-segnali (`pre`, `a=0,15`, `dev` `n=1.546`) e controllo di generalizzazione

| Sotto-segnale isolato (`Hybrid v3`, `pre`, `a=0,15`) | MRR | Δ MRR vs `off` | R@5% | Δ R@5 | R@20% | Δ R@20 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `off` (baseline pura) | 0,5906 | — | 75,81 | — | 92,63 | — |
| Solo `count` *(penalità `required`)* | 0,6174 | +0,0268 | 79,24 | +3,43 pp | 93,34 | +0,71 pp |
| Solo `op` *(operazione API)* | 0,6250 | +0,0344 | 80,72 | +4,91 pp | **94,57** | **+1,94 pp** |
| Solo `type` *(compatibilità tipi)* | 0,6297 | +0,0391 | 80,08 | +4,27 pp | 93,73 | +1,10 pp |
| Solo `lexical` *(`hint` + `target_output`)* | 0,6492 | +0,0586 | 80,66 | +4,85 pp | 94,31 | +1,68 pp |
| `op + count` | 0,6361 | +0,0455 | 82,08 | +6,27 pp | 94,50 | +1,87 pp |
| `op + count + type` | 0,6432 | +0,0526 | 82,47 | +6,66 pp | 94,50 | +1,87 pp |
| **Tutti e 4 combinati (`op+count+type+lex`)** | **0,6517** | **+0,0611** | **82,73** | **+6,92 pp** | 94,50 | +1,87 pp |

- **Zero overfitting confermato (`dev_ablation` → `26` domini `dev` unseen, `n=1.324`)**: selezionando la configurazione ottima solo su `dev_ablation` (`222`q: `off MRR=0,4950 / R@20=85,59%` → `pre_a45 MRR=0,5929 / R@20=95,05%`), sui **26 domini unseen (`1.324`q)** si ottiene `MRR 0,6066 → 0,7081` (`+0,1015`), `R@5 78,02% → 87,76%` (`+9,74 pp`), `R@20 93,81% → 97,36%` (`+3,55 pp`).
- **Impatto sui domini ostici segnalati nella baseline di Jacopo (`off` → `pre_a45`)**: `music_tracker` `R@20 63,2% → 94,7%` (**`+31,6 pp`**), `computer_student` `78,6% → 92,9%` (**`+14,3 pp`**), `shakespeare` `85,7% → 94,3%` (`+8,6 pp`; `R@5 54,3% → 74,3%`), `hockey` `90,0% → 96,7%` (`+6,7 pp`), `food_inspection` `95,7% → 100,0%`.
- **Compressione gratis del contesto**: con `pre` (`a=0,45`), **`Recall@10` (`92,63%`) eguaglia esattamente la `Recall@20` della baseline (`92,63%`)** — aprendo alla possibilità di dimezzare i tool passati all'LLM a parità di copertura.
- **Vantaggio downstream di `Hybrid v3` su `RuleBased`**: `RuleBased` raggiunge il picco già a `a=0,25` (`MRR 0,6590`) e poi decade (`0,6349` a `a=0,45`), mentre `Hybrid v3` scala fino a `a=0,45` (`MRR 0,6916`, **`+0,0326 MRR`, `+4,34 pp R@1`, `+1,61 pp R@20`** sopra il picco di `RuleBased`).

### S6.3 — Punto 3 (`tool_call`) e confronto end-to-end dei 3 punti su `dev_ablation` (`n=222`, `Qwen2.5-7B-Instruct`)

Abbiamo valutato la selezione nativa dell'endpoint e compilazione argomenti (`llama-server --jinja`, `Qwen2.5-7B-Instruct`, `temperature=0`, `top_k=20`) su tutte le `222` query di `dev_ablation` confrontando 5 configurazioni controllate (`R11`, `output/r11_s6_tool_call_dev_ablation.json`).

#### Tabella S6.3 — Ablation di `tool_call` sui 3 punti della pipeline (`R11`, `dev_ablation`, `n=222`, `top_k=20`)

| Condizione (`R11`) | Punto testato | R@20% | Called% | Tool Acc% | Tool\|InK% | Schema Valid% | Full EM (Strict) | Full EM (Norm) | Avg Tok | Latency (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`off_baseline`** | Nessuno (`off`) | 85,59 | 95,95 | 60,36 (`134`) | 70,53 | 94,14 | 53,15 (`118`) | 53,60 (`119`) | 2.574 | 2.488 |
| `post20_a40_no_hint` | Punto 2 (`post_top20`) | 85,59 | 95,50 | 61,71 (`+1,35`) | 72,11 | 93,24 | 51,80 (`-1,35`) | 52,25 (`-1,35`) | 2.574 | 2.523 |
| `tool_call_hint_only` | Punto 3 (`tool_call`) | 85,59 | 98,20 | 63,51 (**`+3,15`**) | **74,21** | 94,14 | 54,05 (`+0,90`) | 54,95 (`+1,35`) | 2.660 | 2.686 |
| `pre_a40_no_hint` | Punto 1 (`pre`) | **94,14** | 95,95 | 64,41 (**`+4,05`**) | 68,42 | 93,69 | 55,86 (`+2,71`) | 56,31 (`+2,71`) | **2.489** | 2.646 |
| **`pre_a40_plus_hint`** | **Punto 1 + 3 (`pre+tool_call`)** | **94,14** | **98,65** | **68,02** (**`+7,66 pp`**) | 72,25 | **95,95** (`+1,81`) | **57,21** (**`+4,06 pp`**) | **58,11** (**`+4,51 pp`**) | **2.576** | **2.421** |

### S6.4 — Conclusione operativa per la pipeline del team

I risultati sperimentali sui 3 punti sono nettissimi e coerenti tra retrieval (`1.546`q) e `tool_call` (`222`q):
1. **Punto 1 (`pre`, `alpha=0,40`) — RACCOMANDATO**: abbatte del `60%` gli shortlister miss a `K=20` (`92,63% → 97,02%`), raddoppia la velocità di convergenza del ranking (rank mediano `2 → 1`, medio `6,39 → 3,62`) e alza da solo `ToolAcc` di `+4,05 pp` e `Full EM` di `+2,71 pp` risparmiando `85` token di prompt.
2. **Punto 2 (`post_top20`) — SCARTATO**: non può recuperare i tool fuori dai top-20 e nel test `tool_call` riduce `Full EM` (`-1,35 pp`).
3. **Punto 3 (`tool_call` soft hint) — RACCOMANDATO IN SINERGIA CON `pre` (`pre+tool_call`)**: da solo aggiunge `+3,15 pp` di `ToolAcc` (`+3,68 pp` su `Tool|InK`); combinato con `pre` genera una **sinergia super-additiva** che porta `ToolAcc` da `60,36%` a **`68,02%` (`+7,66 pp`, `+17` query risolte)**, `Full EM (Norm)` da `53,60%` a **`58,11%` (`+4,51 pp`)**, `Schema Valid` a **`95,95%`**, `Called%` a **`98,65%`** — a **costo netto di token nullo (`+2` token)** e latenza media leggermente inferiore (`2.421 ms` vs `2.488 ms`)!

---

## Step S7 — Test Unitari, Consolidamento e Materiale Finale per Overleaf

**Stato**: `DONE` · **Checkpoint Git**: tag `qp-s7` (`feat/query-parser`) · **Data**: `2026-12-27`  
**Artefatti aggiunti/verificati**: `tests/unit/test_query_parser.py` (`28/28` test passati in `1,16 s`), `docs/nello_query_parser_report.md` (completo `S0`–`S7`), `docs/nello_query_parser_plan.md` (tutti gli step `[x] DONE`).

### S7.1 — Suite di test unitari (`tests/unit/test_query_parser.py`) e audit pre-PR

La suite in `tests/unit/test_query_parser.py` esegue **28 test unitari 100% offline** (`pytest tests/unit/test_query_parser.py -v` → **`28 passed in 1,16 s`**, zero chiamate LLM/GPU, zero accesso all'`holdout`), coprendo 8 aree critiche:
1. **Contratto Pydantic v2 (`4` test)**: round-trip su chiavi esatte `{operation, target_output, params}`, deduplica `target_output`, rifiuto campi extra (`extra="forbid"`), rifiuto `operation` invalida o `hint`/`value` vuoti, coerenza enum in `json_schema_strict()`.
2. **Fallback difensivo & factory (`5` test)**: `NullQueryParser`, `enabled=False`, query vuote, eccezioni/timeout (`TimeoutError` → `None` senza mai far crashare la pipeline), backend sconosciuto.
3. **Baseline deterministica & helper scalari (`3` test)**: `infer_scalar_type_and_value` (inclusa preservazione zeri iniziali `"007"` → `str`), `detect_operation_rules`, estrazione numeri prima del punto fermo, virgolette, date e stagioni.
4. **`LLMQueryParser` con mock client (`4` test)**: registro prompt `v1`/`v2`/`v3` + default `v3`, sanitizzazione `value=""`, fallback automatico `json_schema` → `json_object` + estrazione JSON da blocco Markdown, fallback a `None` su testo malformato.
5. **`HybridQueryParser` & guardrail (`5` test)**: `is_value_grounded_in_query` (numeri, numeri a parole, date testuali, rimozione allucinazioni), rimozione meta-noise (`sort_order`/`highest`) e leak `target_output`, rescue stringhe virgolettate, strip wildcard SQL `%`, disambiguazione `highest proportion` (`max`) vs `percentage of` (`other`), condivisione cache su disco con `LLMQueryParser` (0 chiamate duplicate).
6. **Persistenza & isolamento cache su disco (`1` test)**: scrittura atomica, ricaricamento tra istanze (`0` nuove chiamate) e isolamento per `cache_namespace`.
7. **Helper di integrazione S6 (`5` test)**: `extract_tool_schema_info` su MCP dict, AST dict e `StructuredTool`/Pydantic `args_schema`; `infer_tool_operations` (evita falsi positivi su `phone_number` e `highest number of`); `score_tools_with_parsed_query` (`[0, 1]`, `0,5` neutro su `None`); `apply_parsed_query_rerank` su tutti i 5 modi (`off`, `pre`, `post_top20`, `tool_call`, `pre+tool_call`) + pinning `query_*`; `format_parsed_query_for_prompt`.
8. **Protezione anti-leakage (`1` test)**: verifica che `load_allowed_domains(..., "holdout")` sollevi sempre `ValueError` e che `dev_ablation` (`6`) ⊂ `dev` (`32`).

**Audit del branch `feat/query-parser` rispetto a `dev`**:
- **Zero file condivisi del repo modificati**: tutte le modifiche sono isolate in `agents/custom/`, `scripts/`, `tests/unit/test_query_parser.py` e `docs/nello_query_parser_*.md`.
- **Zero file temporanei, dataset o segreti nel diff** (`.env`, `data/`, `output/` correttamente ignorati da `.gitignore`).
- Branch pronto per apertura manuale della **PR verso `dev`**.

---

### S7.2 — Snippet LaTeX pronti per il report Overleaf (max 6 pagine)

#### Tabella LaTeX 1 — Valutazione Standalone Query Parser (`dev`, `n=1.546` query, 32 domini)

```latex
\begin{table}[t]
\centering
\small
\begin{tabular}{lccccccc}
\toprule
\textbf{Parser} & \textbf{Schema} & \textbf{Op Acc} & \textbf{Rec (Expl/All)} & \textbf{Prec (GT/Grd)} & \textbf{F1} & \textbf{Type (Str/Tol)} & \textbf{Lat. (ms)} \\
\midrule
Empty stub (\texttt{R00a})          & 100.0 &  9.57 &  0.00 /  0.00 &  ---  /  ---  &  0.00 &  ---  /  ---  & 0.004 \\
Rule-Based (\texttt{R01a})          & 100.0 & 83.96 & 63.01 / 55.60 & 78.57 / 99.86 & 69.93 & 90.59 / 99.91 & 0.058 \\
LLM pure v3 (\texttt{R08}, 7B)      & 100.0 & 87.39 & 82.19 / 73.13 & 68.13 / 96.30 & 74.50 & 92.63 / 99.93 & 1107.2 \\
\textbf{Hybrid v3 (\texttt{R09})}   & \textbf{100.0} & \textbf{87.97} & \textbf{82.19} / 72.63 & 73.18 / \textbf{99.85} & \textbf{77.42} & \textbf{92.78 / 99.93} & \textbf{0.042*} \\
\textit{Unseen 26 dom. ($n{=}1324$)} & 99.85 & 88.44 & 82.69 / 73.47 & 73.47 / 99.94 & 77.81 & 92.93 / 99.92 & 0.042* \\
\bottomrule
\end{tabular}
\caption{Standalone Query Parser evaluation on VAKRA Task~2 Dev-Set (32 domains, 1{,}546 queries; \texttt{Qwen2.5-7B-Instruct}). *Cached latency.}
\label{tab:qp-standalone}
\end{table}
```

#### Tabella LaTeX 2 — Ablation sui 3 punti della pipeline (`R10` Retrieval `dev` `n=1.546` + `R11` `tool_call` `dev_ablation` `n=222`)

```latex
\begin{table}[t]
\centering
\small
\begin{tabular}{lccccccc}
\toprule
& \multicolumn{3}{c}{\textbf{Retrieval (\texttt{dev}, $n{=}1546$)}} & \multicolumn{4}{c}{\textbf{Tool Call (\texttt{dev\_ablation}, $n{=}222$, $K{=}20$)}} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-8}
\textbf{Placement Mode} & \textbf{MRR} & \textbf{R@5} & \textbf{R@20} & \textbf{R@20} & \textbf{Tool Acc} & \textbf{Schema} & \textbf{Full EM (Norm)} \\
\midrule
\texttt{off} (MiniLM baseline)        & 0.5906 & 75.81 & 92.63 & 85.59 & 60.36 & 94.14 & 53.60 \\
\texttt{post\_top20} ($\alpha{=}0.40$) & 0.6539 & 82.73 & 92.63 & 85.59 & 61.71 & 93.24 & 52.25 \\
\texttt{tool\_call} (soft hint only)  & 0.5906 & 75.81 & 92.63 & 85.59 & 63.51 & 94.14 & 54.95 \\
\texttt{pre} ($\alpha{=}0.40$)        & 0.6905 & \textbf{86.55} & \textbf{97.02} & \textbf{94.14} & 64.41 & 93.69 & 56.31 \\
\textbf{\texttt{pre+tool\_call}}      & \textbf{0.6905} & \textbf{86.55} & \textbf{97.02} & \textbf{94.14} & \textbf{68.02} & \textbf{95.95} & \textbf{58.11} \\
\bottomrule
\end{tabular}
\caption{Pipeline placement ablation for the Structured Query Parser (\texttt{Hybrid v3}). Soft pre-shortlisting combined with soft tool-call hints (\texttt{pre+tool\_call}) achieves super-additive gains with zero net token overhead (+2 tokens).}
\label{tab:qp-integration}
\end{table}
```

---

### S7.3 — 3 casi qualitativi reali (pronti per paper e discussione da 20 minuti)

1. **Successo #1 — Punto 1 (`pre`) recupera un shortlister miss (`hockey`, 206 API)**:
   - *Query*: *"Among the players who won an award in the year 1983, how many of them play the position of goalie?"*
   - *`parsed_query` (`Hybrid v3`)*: `operation="count"`, `params=[year=1983 (int), position="goalie" (str)]`.
   - *`off_baseline`*: `all-MiniLM-L6-v2` lascia `get_count_players_by_position_and_year` **fuori dai top-20** → l'LLM non vede l'API giusta e non effettua alcuna chiamata (`None`).
   - *`pre+tool_call`*: lo score soft (`op=count` + 2 parametri `(str, int)`) porta `get_count_players_by_position_and_year` nei top-20 → l'LLM la seleziona e compila correttamente `pos="G", year="1983"`.

2. **Successo #2 — Punto 3 (`tool_call` hint) disambigua API quasi identiche nei top-20 (`computer_student`)**:
   - *Query*: *"How many people teaches course no.11?"* (l'API giusta `get_instructor_count_by_course` è già nei top-20).
   - *`off_baseline`*: `Qwen2.5-7B` si confonde e chiama `get_instructors_by_course_level(courseLevel1="Level_11", courseLevel2="Level_11")`.
   - *`tool_call_hint_only`*: l'hint strutturato (`Requested operation: count`, `course = 11 (int)`) guida l'LLM su `get_instructor_count_by_course(course_id=11)` (**ExactMatch esatto**).

3. **Limite strutturale — Perché `PARTIAL_GO` + segnali *soft* (e mai filtri *hard*) (`address` & `bike_share_1`)**:
   - *Query A (`address`)*: *"In the state where Lisa Murkowski is the representative, how many cities have zero employees?"* → `Hybrid v3` estrae `["Lisa Murkowski", 0]` (semanticamente perfetto), ma il GT richiede `first_name="Murkowski", last_name="Lisa"` (splittati e invertiti nello schema!).
   - *Query B (`bike_share_1`)*: *"What is the longest trip duration that started and ended August 29, 2013?"* → `Hybrid v3` estrae `["2013-08-29"]`, mentre il GT richiede `start_date_pattern="8/29/2013%"` e `end_date_pattern="8/29/2013%"` duplicati.
   - *Lezione progettuale*: insieme all'`11,75%` di parametri impliciti DB (es. `Yes`/`1`/`0`/`limit=1`), questi casi spiegano perché il tetto standalone automatico sta sotto il `95%` e perché **usare il parser come segnale soft continuo `[0, 1]`** (anziché filtro booleano di esclusione) è la scelta architetturale vincente.

---

### S7.4 — Guida rapida di integrazione per il team (1 riga)

```python
from agents.custom.query_parser import (
    create_query_parser,
    score_tools_with_parsed_query,      # Riccardo (scorers.py) / Matilde (hybrid_shortlister.py)
    apply_parsed_query_rerank,          # Matilde: mode="pre" (o "off"), alpha=0.40
    format_parsed_query_for_prompt,     # Jacopo (tool_executor.py): soft hint nel prompt
)

# Usa la cache Dev-Set completa (1.546/1.546) a costo GPU zero (0,04 ms/query):
qp = create_query_parser(
    "hybrid",
    prompt_version="v3",
    cache_path="output/cache_qp_qwen7b_v3.json",
)
parsed = qp.parse(query)  # dict conforme al contratto, oppure None se disabilitato/errore
qp_scores = score_tools_with_parsed_query(tools, parsed)  # dict[tool_name, float in 0..1]
hint_text = format_parsed_query_for_prompt(parsed)        # "" se parsed is None
```
