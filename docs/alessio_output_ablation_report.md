# Report Tecnico Vivo — Output Diretto, Split Anti-Leakage e Guida Flag CLI (VAKRA Task 2)

- **Autore:** Alessio (Membro 5)
- **Task benchmark:** VAKRA — Task 2 (`capability_2_dashboard_apis`: *Large-Scale Tool Selection*)
- **File di proprietà:**
  - `scripts/check_multitool.py` (check single-tool vs multi-tool su `data/train`)
  - `agents/custom/output_formatter.py` + `tests/unit/test_output_formatter.py`
  - `configs/splits.json` (split fisso Dev / Dev-Ablation / Hold-out)
  - `benchmark_runner.py` (wiring flag CLI modulari) + `tests/unit/test_runner_flags.py`
  - `scripts/summarize_ablation.py` + `tests/unit/test_summarize_ablation.py`
- **Branch:** `feat/output-ablation` (PR #4 mergiata su `dev` @ `91d53bc`; aggiornamenti successivi sullo stesso branch)
- **Ultimo aggiornamento:** `2026-12-30`

---

## 1. Sintesi Esecutiva & Motivazione

Dalla baseline del gruppo su **VAKRA Task 2** (`LangGraphReActAgent` + `ToolShortlister` `all-MiniLM-L6-v2`, `top_k=20`, `Qwen2.5-14B-Instruct`, 144 query su `hockey`, `shakespeare`, `music_tracker`; vedi `docs/riepilogo_setup_e_baseline.md`):

- **ExactMatch:** `85/144` (`59,0%`), più `+4` corrette dal `CorrectnessJudge` (`89/144` query con dati giusti).
- **Accuracy finale:** `51/144` (`35,4%`).
- **Principale collo di bottiglia:** **`38/144` (`26,4%` del totale, pari al `42,7%` delle 89 query con dati giusti)** falliscono esclusivamente al `GroundednessJudge`, perché nella fase finale l'LLM rielabora il risultato del tool aggiungendo stime, commenti o calcoli extra assenti dall'output API.

Il modulo Membro 5 affronta questo collo di bottiglia e fornisce l'infrastruttura sperimentale comune a tutto il team:
1. verifica empirica multi-tool sull'intero dataset pubblico Task 2;
2. bypass deterministico della rielaborazione LLM (`raw` vs `clean`) con fallback di sicurezza e pulizia retry;
3. split fisso anti-leakage condiviso su `dev`;
4. flag CLI modulari (tutti spenti di default) in `benchmark_runner.py` e script automatico per la tabella finale di ablation.

---

## 2. Check Multi-Tool su Tutti i 40 Domini (`scripts/check_multitool.py`)

Prima di progettare il bypass dell'output, abbiamo verificato su tutto `data/train/capability_2_dashboard_apis/` quante query richiedano più di una chiamata API.

- **Metodo:** lettura standard (`json.load`) sui 37 file compatti e lettura in streaming a blocchi da 4 MB sui 3 file con `tool_response` enormi (`movie_platform.json` `2,10 GB`, `talkingdata.json` `566,9 MB`, `bike_share_1.json` `315,3 MB`), con cross-check del numero di query contro `input/*.json`.
- **Comando:**
  ```bash
  python scripts/check_multitool.py --output output/multitool_check_task2.json
  ```

| Metrica | Risultato su `data/train` (40 domini) |
| :--- | :---: |
| Domini analizzati | **40 / 40** |
| Query totali | **1.860** |
| Query con **0** tool | `0` (`0,0%`) |
| Query con **1** tool (single-tool) | **`1.860` (`100,0%`)** |
| Query con **2+** tool (multi-tool) | `0` (`0,0%`) |
| Cross-check conteggi vs `input/*.json` | **OK (40/40)** |

**Conclusione:** il 100% delle query Task 2 mappa a una singola chiamata API atomica; il bypass diretto dell'output è quindi strutturalmente sicuro sull'intero benchmark.

---

## 3. Modulo Output Diretto (`agents/custom/output_formatter.py`)

Quando un tool restituisce un dato valido, il modulo sostituisce la risposta discorsiva dell'LLM con l'output deterministico del tool stesso, eliminando allucinazioni e calcoli extra.

### 3.1 Logica implementata
1. **Validazione payload (`is_valid_tool_result` / `_has_valid_payload`):**
   - considera **validi** `0`, `0.0` e `False` (es. `{"count": 0}` è una risposta reale, non vuota);
   - scarta come **invalidi** `None`, stringhe vuote, `"No result"`, errori/eccezioni (`"Error: ..."`, `"Exception: ..."`, `"Traceback..."`), JSON di errore (`{"error": ...}`, `"status": "failed"`) e contenitori vuoti (`[]`, `{}`).
2. **Due modalità deterministiche (`format_tool_result`):**
   - **`raw`:** restituisce il JSON/testo grezzo del tool intatto;
   - **`clean`:** formatta senza LLM (estrae il valore dai dizionari REST a singola chiave es. `{"goals": 42}` → `"42"`, appiattisce liste SQL a colonna singola es. `[[1], [3], [15]]` → `"1, 3, 15"`, gestisce righe multi-colonna e liste di dizionari).
3. **Bypass, fallback e pulizia retry (`format_direct_output` / `DirectOutputFormatter`):**
   - **0 chiamate o tutte fallite/vuote** → **fallback** (`used_bypass=False`), mantiene la risposta dell'LLM.
   - **1 chiamata valida (anche dopo retry falliti)** → **bypass** (`used_bypass=True`) e mantiene in `selected_tool_calls` **solo la chiamata vincente**, ripulendo i retry falliti dalla sequenza valutata (in accordo con la **Q&A ufficiale A2** in `docs/Q-A.md`) mentre la `trajectory` completa resta nei log per debug.
   - **2+ chiamate valide** → politica configurabile `on_multiple_valid="last"` (default) oppure `"fallback"`.
4. **Predisposizione per Membro 4 (Jacopo):** funziona standalone sulla baseline (per l'ablation), ed è pronto a ricevere l'esito di validità esterno dal validatore di Jacopo (es. `"is_valid": True/False`) e ad essere usato dentro il suo grafo LangGraph per saltare anche la latenza dell'ultima chiamata LLM.

- **Copertura test offline:** **34/34** unit test passati (`pytest tests/unit/test_output_formatter.py`).

---

## 4. Split Fisso Anti-Leakage (`configs/splits.json`)

I 40 domini pubblici di `data/train/capability_2_dashboard_apis/` sono divisi per **domini interi** (zero overlap di dominio), stratificati per taglia del catalogo API (`Large >140`, `Medium 80–140`, `Small <80`):

| Split | Domini | Query | Stratificazione (L / M / S) | Scopo |
| :--- | :---: | :---: | :---: | :--- |
| **`dev`** | 32 | 1.546 | 7 / 13 / 12 | Sviluppo, tuning, error analysis (include tutti i domini già ispezionati e i 3 file enormi) |
| └ **`dev_ablation`** *(⊂ `dev`)* | 6 | 222 | 2 / 2 / 2 | Pista comune veloce per baseline unica e ablation (`hockey`, `world_development_indicators`, `shakespeare`, `food_inspection`, `computer_student`, `music_tracker`) |
| **`holdout`** | 8 | 314 | 2 / 3 / 3 | **Busta chiusa** fino alla valutazione finale su Groq (`soccer_2016`, `books`, `beer_factory`, `disney`, `airline`, `college_completion`, `european_football_1`, `mental_health_survey`; tutti i file ≤ 0,07 MB) |

---

## 5. Guida Viva ai Flag CLI (`benchmark_runner.py`)

**Regola comune di ablation:** tutti i flag aggiunti dal team sono **spenti di default**, quindi lanciare `benchmark_runner.py` senza nuovi flag riproduce al 100% la baseline originale.

### 5.1 Flag già attivi e testati

| Flag | Valori | Default | Modulo | Comportamento |
| :--- | :--- | :---: | :--- | :--- |
| `--split` | `dev` \| `dev_ablation` \| `holdout` | `None` | Membro 5 | Carica i domini da `configs/splits.json` (mutuamente esclusivo con `--domain`) |
| `--output-mode` | `off` \| `raw` \| `clean` | `off` | Membro 5 | Sostituisce la risposta LLM con l'output diretto del tool e rimuove i retry falliti |
| `--query-parser` | `off` \| `rule_based` \| `hybrid` \| `llm` | `off` | Membro 1 | Attiva il Query Parser di Nello (`agents/custom/query_parser.py`) |
| `--qp-cache` | `<path JSON>` | `None` | Membro 1 | Cache su disco del Query Parser (es. `output/cache_qp_qwen7b_v3.json`, costo GPU zero) |
| `--qp-hint` | flag booleano | `False` | Membro 1 | Inietta il soft hint strutturato come `SystemMessage` per l'LLM senza sporcare lo shortlister (richiede `--query-parser != off`) |

### 5.2 Flag pianificati (in attesa di merge su `dev`)

| Flag previsti *(da confermare sul gruppo)* | Modulo | Stato |
| :--- | :--- | :--- |
| `--shortlister baseline\|hybrid`, `--embedding-model`, `--alpha`, `--parser-weight` | Membro 2 + 3 (Riccardo + Matilde) | In attesa di merge di `feat/hybrid-shortlister` su `dev` |
| `--adaptive-topk` *(+ soglia/min_k/max_k)* | Membro 3 (Matilde) | In sviluppo su `feat/hybrid-shortlister` |
| `--use-tool-validator`, `--max-retries` | Membro 4 (Jacopo) | In attesa di `agents/custom/tool_executor.py` |

### 5.3 Comandi pronti per le run su `dev_ablation` e la tabella finale

```bash
# Test unitari offline (Membro 5 + Membro 1)
pytest tests/unit/test_output_formatter.py tests/unit/test_runner_flags.py \
       tests/unit/test_summarize_ablation.py tests/unit/test_query_parser.py -v

# 1. Baseline comune (tutti i flag spenti)
python benchmark_runner.py --capability_id 2 --split dev_ablation \
  --top-k-tools 20 --temperature 0 --output output/ablation_baseline

# 2. Baseline + Output diretto (JSON grezzo)
python benchmark_runner.py --capability_id 2 --split dev_ablation \
  --top-k-tools 20 --temperature 0 --output-mode raw --output output/ablation_output_raw

# 3. Baseline + Output diretto (testo pulito deterministico)
python benchmark_runner.py --capability_id 2 --split dev_ablation \
  --top-k-tools 20 --temperature 0 --output-mode clean --output output/ablation_output_clean

# 4. Baseline + Query Parser soft hint (usa cache pre-calcolata di Nello)
python benchmark_runner.py --capability_id 2 --split dev_ablation \
  --top-k-tools 20 --temperature 0 --query-parser hybrid \
  --qp-cache output/cache_qp_qwen7b_v3.json --qp-hint --output output/ablation_qp_hint

# 5. Genera tabella Markdown + CSV dai results.json dell'evaluator
python scripts/summarize_ablation.py \
  baseline=output/eval_baseline.json \
  +output_raw=output/eval_output_raw.json \
  +output_clean=output/eval_output_clean.json \
  --csv output/ablation_table.csv
```

Lo script `scripts/summarize_ablation.py` legge qualsiasi `results.json` di `evaluator/evaluator.py` (sia Judge locale `k=1` sia Groq `k=3`) ed estrae automaticamente `N`, `Accuracy`, `Delta Acc`, `ExactMatch`, `Grounded`, `Pass@K`, `Pass^K`, `ExtraSteps` e `AvgTools` (dai `*_tools.json` se disponibili).

---

## 6. Tabella Risultati Ablation & Scheletro LaTeX *(sezione viva — da compilare con le run GPU)*

Configurazione comune di riferimento su **`dev_ablation`** (`6` domini, `222` query): `Qwen2.5-14B-Instruct` (`Q4_K_M`, temp `0`, contesto `16k`), `top_k=20`, Judge locale `k=1`.

| Step Ablation | N | Accuracy | Δ Acc | ExactMatch | Grounded | Pass@K | Pass^K | ExtraSteps | AvgTools |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` (`MiniLM`, `top_k=20`) | 222 | *TBD* | — | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | 20.0 |
| `+output_raw` | 222 | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | 20.0 |
| `+output_clean` | 222 | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | 20.0 |
| `+query_parser (hint)` | 222 | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | 20.0 |
| `+hybrid_shortlister (BGE+BM25+QP)` | 222 | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | 20.0 |
| `+adaptive_topk` | 222 | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| `+io_validation_retry` | 222 | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| **`full_pipeline`** | 222 | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |

```latex
\begin{table}[t]
\centering
\small
\begin{tabular}{lccccccc}
\toprule
\textbf{Configuration} & \textbf{Acc} & \textbf{$\Delta$ Acc} & \textbf{EM} & \textbf{Grd} & \textbf{Pass@K} & \textbf{Extra} & \textbf{Tools} \\
\midrule
Baseline (\texttt{MiniLM}, $K{=}20$) & -- & -- & -- & -- & -- & -- & 20.0 \\
+ Direct Output (\texttt{raw})       & -- & -- & -- & -- & -- & -- & 20.0 \\
+ Direct Output (\texttt{clean})     & -- & -- & -- & -- & -- & -- & 20.0 \\
+ Hybrid Retrieval (BGE + BM25 + QP) & -- & -- & -- & -- & -- & -- & 20.0 \\
+ Adaptive Top-K                     & -- & -- & -- & -- & -- & -- & -- \\
+ I/O Validation \& Retry            & -- & -- & -- & -- & -- & -- & -- \\
\textbf{Full Pipeline}               & -- & -- & -- & -- & -- & -- & -- \\
\bottomrule
\end{tabular}
\caption{End-to-end ablation study on VAKRA Task~2 \texttt{dev\_ablation} (6 domains, 222 queries, \texttt{Qwen2.5-14B-Instruct}).}
\label{tab:end2end-ablation}
\end{table}
```
