# Riepilogo setup, fix e primi test sulla Task 2

## 1. Come siamo partiti e in che ordine ci siamo mossi

1. Creato un ambiente Python 3.11 con `mamba` (`vakra`) e installato il progetto e le dipendenze con `pip install -e ".[init]"` e `pip install -r requirements_benchmark.txt`.
2. Lanciato `make download`. Senza accesso al test set gated, scarica automaticamente lo split pubblico `data/train` (40 domini effettivi per la Task 2, ~35 GB in totale con i database).
3. Scelta dei modelli a costo zero:
   - Per l'agente, invece di usare API a pagamento, ho fatto girare `Qwen2.5-14B-Instruct` (GGUF `Q4_K_M`) in locale sulla RTX 5070 12GB usando `llama-server` (`llama.cpp` compilato con CUDA). Espone un endpoint compatibile OpenAI su `http://localhost:8080/v1`, quindi nel runner basta usare `--provider openai` impostando `OPENAI_BASE_URL` nel `.env`.
   - Per il Judge all'inizio ho provato Groq free tier (`JUDGE_BACKEND=groq`, modello `openai/gpt-oss-120b`), ma ha limiti stretti che ci hanno costretto ad aggiungere anche il Judge locale per le prove di sviluppo.
4. Fatto `make build` e avviato solo il container `capability_2_dashboard_apis` con `make start-capability2` (non serve tirare su gli altri 3 container né ChromaDB).
5. Primi test su `hockey` (2 query):
   - Primo tentativo senza limiti sugli strumenti: crash immediato perché passare tutte e 206 le API di `hockey` insieme al modello saturava 59.152 token (contro i 16.384 di contesto). Quindi `--top-k-tools` è obbligatorio sui domini grandi.
   - Secondo tentativo con `--top-k-tools 20`: le chiamate andavano tutte in errore (`Input validation error`). Indagando ho scoperto un bug dovuto alla versione di `mcp` installata (`2.3.0`, vedi sotto).
   - Sistemato quello, le stesse 2 query su `hockey` sono passate da oltre 3 minuti e mezzo di errori a 8 secondi totali, chiamando le API giuste al primo colpo.
6. Test della Recall dello shortlister su tutto il dataset: prima di bruciare tempo e chiamate LLM, ho scritto uno script (`scripts/eval_tool_recall.py`) per misurare quanto spesso lo shortlister di default (`all-MiniLM-L6-v2`) riesce a mettere il tool giusto nei top-K.
7. Baseline end-to-end su 3 domini (144 query): ho scelto 3 domini interi di dimensioni e difficoltà diverse (`hockey`, `shakespeare`, `music_tracker`), fatto girare `LangGraphReActAgent` con `Qwen2.5-14B` e `--top-k-tools 20`, validato i JSON con `validate_output.py` e poi lanciato `evaluator/evaluator.py` prima con Groq e poi con il Judge locale.

## 2. Cosa ho modificato nel codice (e perché)

Sono tutti bugfix o modifiche abilitanti per far girare l'ambiente senza intoppi per tutti e 5; non ho ancora toccato l'architettura dell'agente.

- `benchmark_runner.py`: spostato `load_dotenv()` prima degli import locali. Nel file originale veniva chiamato dopo l'import di `benchmark.runner_helpers`, ma `runner_helpers.py` legge `CAPABILITY_2_DIR` subito all'import, quindi ignorava il `.env` e cercava sempre in `data/test/` (che è vuoto).
- `agents/mcp_tool_wrapper.py`, `benchmark/validate_clients.py`, `environment/tool_checksums.py`: nei requirements del repo c'è `mcp>=1.0.0` senza tetto massimo, quindi `pip` installa `mcp 2.3.0`. Il problema è che `mcp 2.x` ha rinominato `inputSchema` in `input_schema`. Non trovando `inputSchema`, il wrapper passava `args_schema=None` a LangChain: il modello non vedeva i veri parametri delle API, vedeva solo `config`/`args`/`kwargs` interni di LangChain e sbagliava ogni chiamata. Ora i 3 file supportano sia `inputSchema` (`1.x`) che `input_schema` (`2.x`).
- `evaluator/judge.py`:
  1. Aggiunto `ChatOpenAICompatible` / `JUDGE_BACKEND=openai` per usare `llama-server` locale come Judge in sviluppo.
  2. Fixato un bug del repo originale su `CorrectnessJudge._find_first_json_object`: mancava `@staticmethod`, quindi appena il Judge rispondeva con testo extra o blocchi ```` ```json ```` invece che JSON puro, `evaluator.py` crashava con `TypeError` (su Groq non si era visto perché `gpt-oss-120b` risponde quasi sempre in JSON puro; su Qwen è saltato fuori subito su 45 sample).
- `scripts/eval_tool_recall.py` (nuovo): calcola la `Recall@K` dello shortlister confrontando i candidati restituiti con i tool ground-truth nei JSON di `output/`, senza chiamare LLM.

`.env` e `output/` restano fuori da Git grazie a `.gitignore`.


## 3. I risultati ottenuti (dati grezzi)

### A. Tool Recall@K dello shortlister baseline (`all-MiniLM-L6-v2`)
Eseguito su tutti i 40 domini di `data/train/capability_2_dashboard_apis/output/` (1.860 query totali, salvato in `output/baseline_tool_recall.json`):

- Recall@5: `1405 / 1860 = 75,54%`
- Recall@10: `1590 / 1860 = 85,48%`
- Recall@20: `1718 / 1860 = 92,37%`
- Recall@30: `1772 / 1860 = 95,27%`
- Recall@50: `1816 / 1860 = 97,63%`

Qualche esempio sui singoli domini (motivo per cui ho scelto quei 3 dopo):
- domini grandi dove comunque se la cava bene: `mondial_geo` (283 API, R@20=100%), `hockey` (206 API, R@5=70,0%, R@20=90,0%);
- domini dove lo shortlister fatica molto: `music_tracker` (45 API, R@5=47,4%, R@20=63,2%), `computer_student` (R@20=78,6%), `shakespeare` (94 API, R@5=54,3%, R@20=85,7%).

### B. Groq Judge vs Judge Locale
Sulla run da 144 query (`hockey` 90, `shakespeare` 35, `music_tracker` 19), `benchmark_runner.py` ne ha chiuse 139/144 (5 fallite/timeout) e `validate_output.py` ha dato `PASSED` su tutti e 3 i file.

Valutando con Groq free (`gpt-oss-120b`), il punteggio totale sembrava 27,8% (40/144), ma era falsato da 46 errori di rate-limit Groq:
- limite di 100 richieste al giorno (RPD): bloccati tutti i 35 sample di `shakespeare` e 6 di `music_tracker`;
- limite di 8.000 token al minuto (TPM): bloccati 5 sample di `hockey` con risposte API molto lunghe.

Sui 98 sample valutati davvero da Groq, l'accuracy era 40/98 (40,8%).

Rilanciando la valutazione col Judge locale (`Qwen2.5-14B-Instruct`) dopo il fix di `judge.py`, abbiamo avuto 0 errori su 144 sample:

| Dominio | # API | Query | Recall@20 | ExactMatch | CorrectnessJudge (extra) | Grounded / Valutati | Score Finale | avg_extra_steps |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| hockey | 206 | 90 | 90,0% | 59 / 90 (65,6%) | +2 | 34 / 61 | 34 / 90 (37,8%) | 0,87 |
| shakespeare | 94 | 35 | 85,7% | 21 / 35 (60,0%) | +1 | 15 / 22 | 15 / 35 (42,9%) | 0,57 |
| music_tracker | 45 | 19 | 63,2% | 5 / 19 (26,3%) | +1 | 2 / 6 | 2 / 19 (10,5%) | 0,42 |
| Totale | — | 144 | — | 85 / 144 (59,0%) | +4 | 51 / 89 | 51 / 144 (35,4%) | — |

Confronto tra i due Judge sui 98 sample validi di Groq:
- accordo: `90 / 98 = 91,8%` (`both_1 = 33`, `both_0 = 57`);
- nei restanti 8 casi discordanti: `groq=1, local=0` in 7 casi vs `groq=0, local=1` in 1 solo caso.

Quindi il Judge locale non solo concorda quasi al 92% con Groq, ma è leggermente più severo: ottimo per sviluppare senza gonfiare i numeri.

### C. Dove si perdono i 93 fallimenti (su 144 query)
1. Shortlister Miss (19 / 144 = 13,2%): il tool giusto non entra proprio nei top-20.
2. Scelta o chiamata API sbagliata (36 / 144 = 25,0%): il tool giusto era nei top-20, ma l'agente chiama un endpoint simile sbagliato oppure passa parametri errati.
3. Risposta non grounded (38 / 144 = 26,4%): l'agente chiama l'API giusta e ottiene i dati giusti (`ExactMatch=1` o `Correctness=1`), ma poi nella risposta finale aggiunge calcoli, stime o frasi non presenti nell'output del tool e il `GroundednessJudge` lo boccia.

Esempi concreti dai log:
- Shortlister miss (`music_tracker`, `afabd538bbfe-1e6393fbcdbe`): alla domanda *"How many releases are tagged '1980s'?"*, `get_count_tags_by_pattern(tag_pattern="1980s")` resta fuori dai top-20; l'agente ripiega su `get_tag_count_by_tag_year_range_release_type` inventando filtri non richiesti (`min_group_year=1980`, `max_group_year=1989`, `release_type="audio"`).
- Chiamata sbagliata (`hockey`, `308738b8195d-da7a9875660c`): alla domanda *"How many coaches worked a temporary term in the year 2007?"*, il tool giusto `get_count_coaches_by_year_and_notes` era nei top-20, ma l'agente chiama `get_sum_losses_interim_coaches` e infila persino un commento testuale dentro il campo `year`.
- Ungrounded (`hockey`, `308738b8195d-685483bbee95`): l'agente chiama esattamente `get_goalie_details(tm_id="COL", start_year="2000", end_year="2010")`, ma nella risposta finale prova a stimare/calcolare le età attuali e il Judge lo boccia (*"The response includes non-trivial common sense reasoning to calculate current ages."*).


## 4. Cosa ci dicono questi numeri

Il dato più evidente è la groundedness: su 89 query in cui l'agente aveva già azzeccato le API e ottenuto i dati giusti (85 ExactMatch + 4 Correctness), ne perdiamo 38 (il 42,7%) solo per come scrive la risposta finale. È probabilmente il punto su cui si guadagna di più con meno fatica.

Il secondo blocco di errori (36 query, 25%) è la confusione tra API simili e la compilazione dei parametri: anche quando il tool giusto è tra i 20 candidati, il loop ReAct standard sceglie spesso l'endpoint vicino ma sbagliato o sbaglia gli argomenti.

Lo shortlister (`all-MiniLM-L6-v2` su solo `name: description`) a `K=20` perde "solo" il 13,2% globale, ma sui domini ostici come `music_tracker` crolla (Recall@20 = 63,2% -> Accuracy = 10,5%), e a `K=5/10` perde il 15–25% un po' ovunque. Migliorarlo serve sia a recuperare quei casi sia a passare meno tool all'LLM riducendo il rumore nel prompt.


## 5. Proposte e domande da portare al prof

Idee tecniche su cui lavorare:
1. Shortlister migliore: invece di indicizzare solo `name: description` con `MiniLM`, includere anche nomi/descrizioni dei parametri OpenAPI e path REST, provando retrieval ibrido (BM25 + dense embeddings) ed eventuale reranker per alzare la Recall@10 e ridurre il rumore passato all'agente.
2. Orchestrazione più guidata e gestione errori: strutturare il flusso invece del ReAct monolitico (selezione tool, validazione dei parametri sullo schema JSON prima della chiamata, retry/fallback controllato su errori o risposte vuote, riducendo anche `extra_steps`).
3. Sintesi finale strettamente grounded: vincolare il prompt di sintesi a riportare solo i fatti presenti negli output dei tool (niente calcoli/stime extra o conoscenza parametrica) con un controllo prima della risposta finale.
4. Confronto multi-modello (se avanza tempo): testare la pipeline migliorata anche su un modello più piccolo (es. `Qwen2.5-7B` o `Llama-3.1-8B`) per vedere quanto l'architettura compensa la taglia del modello.

Cose pratiche da farci confermare dal prof:
1. Split dei dati: visto che non abbiamo `VAKRA-GatedTest`, va bene dividere i 40 domini pubblici di `data/train` in un Dev-Set stratificato per sviluppo/ablation e un Hold-out Set fisso tenuto fuori fino alla valutazione finale?
2. Uso del Judge locale vs Groq: va bene usare il Judge locale (`Qwen2.5-14B`, ~92% di accordo con Groq e leggermente più severo) per tutte le iterazioni sul Dev-Set, e tenere Groq (`gpt-oss-120b`) solo per baseline finale e test finali sull'Hold-out (spezzando le run sotto le 100 req/giorno)?
3. Perimetro: lavorare su questi 3 colli di bottiglia (retrieval + orchestrazione/parametri + groundedness) con ablation study è un perimetro adeguato per chiudere il progetto in 1–2 settimane?
