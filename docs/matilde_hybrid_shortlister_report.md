# VAKRA · Capability 2 — Fusione degli score e selezione adattiva delle API

Matilde · Membro 3 · `feat/hybrid-shortlister` · v1 · Baseline dev e fusione a K fisso

**Domanda di ricerca.** Quante API possiamo evitare di presentare a Qwen mantenendo la copertura della Top-20? Studiamo prima il ranking a K fisso, poi il costo e l’effetto della scelta di K. Le misure iniziali riguardano il retrieval offline.

## S0 — Setup e protocollo

- Codice di riferimento locale al momento delle prove MiniLM, `eab2e1f`. Split di [Alessio](../configs/splits.json) acquisito con `476ac85`. I due commit differiscono per configurazione e documentazione.
- Dev di 32 domini e 1.546 domande. Il sottoinsieme dev_ablation contiene 6 domini e 222 domande. Gli 8 domini holdout restano esclusi dallo sviluppo.
- Cataloghi ricostruiti offline dalle firme e dai metadati FastAPI. 3.372 strumenti nel dev, di cui 640 nel dev_ablation. Si usano nomi, descrizioni e schemi pubblici. I valori gold servono soltanto per misurare i risultati.
- Python 3.11 su CPU. La baseline usa `all-MiniLM-L6-v2`. La prova di integrazione in S3 usa BGE-base, BM25 e il parser a regole. Il ramo di lavoro è allineato a `9ee024d` per questa verifica.

## S1 — Replica preliminare della baseline

Per ogni dominio abbiamo codificato `nome: descrizione`, normalizzato i vettori e ordinato gli strumenti per coseno decrescente. Sui tre domini già disponibili abbiamo conservato 22.685 score grezzi. Le Top-20 coincidono per nomi e ordine con quelle della run di Jacopo `capability_2_dec_18_09_46am` su 144/144 domande. La verifica riguarda questi tre domini.

| Dominio | API | Query | Hit a K=20 | MRR |
|---|---:|---:|---:|---:|
| hockey | 206 | 90 | 81 | 0,5763 |
| shakespeare | 94 | 35 | 30 | 0,3233 |
| music_tracker | 45 | 19 | 12 | 0,3324 |
| Totale | 345 | 144 | 123 | 0,4826 |

Ogni turno ha una sola API gold. Recall@K misura la quota di turni con la gold nelle prime K posizioni. MRR è la media per turno del reciproco della posizione della gold nel ranking completo, a partire da 1.

| K | Hit su 144 | Recall@K |
|---:|---:|---:|
| 5 | 91 | 63,19% |
| 10 | 109 | 75,69% |
| 20 | 123 | 85,42% |
| 30 | 129 | 89,58% |

Passare da 20 a 30 recupera 6 domande aggiuntive, ma espone 10 API in più per ogni domanda. Il prossimo esperimento deve verificare se si possono concentrare quei posti aggiuntivi sulle query che ne beneficiano. Questa replica parziale non è confrontabile direttamente con i risultati su 222 o 1.546 query. I risultati storici di questa prova restano separati dalla replica completa.

### S1.1 — Baseline di riferimento sui 32 domini dev

La baseline misura il punto di partenza del retrieval prima della fusione, del parser, delle penalità e della scelta adattiva di K. Il confronto principale è MiniLM originale a K=20. Qwen e judge non intervengono in questa misura.

**Metodo.** Con il codice a `476ac85` abbiamo selezionato esclusivamente i 32 domini dev da `configs/splits.json`, verificando la disgiunzione dall’holdout. Per ciascuna delle 1.546 domande abbiamo ordinato il catalogo del suo dominio usando solo il testo della domanda e nome e descrizione delle API. Le prime posizioni coincidono con `ToolShortlister.shortlist` per tutte le domande, usando il massimo K richiesto inferiore alla dimensione del catalogo come in `scripts/eval_tool_recall.py`. Per K almeno pari alla dimensione del catalogo si considerano tutte le API. Le 222 domande di dev_ablation sono un sottoinsieme della stessa esecuzione.

| Indicatore | Dev · 32 domini | Dev ablation · 6 domini |
|---|---:|---:|
| Recall@5 | 1.172/1.546 (75,81%) | 139/222 (62,61%) |
| Recall@10 | 1.330/1.546 (86,03%) | 166/222 (74,77%) |
| **Recall@20** | **1.432/1.546 (92,63%)** | **190/222 (85,59%)** |
| Recall@30 | 1.470/1.546 (95,08%) | 201/222 (90,54%) |
| Recall@50 | 1.508/1.546 (97,54%) | 215/222 (96,85%) |
| MRR sul ranking completo | 0,5906 | 0,4950 |

| Dominio dev_ablation | Query | Hit a 20 | Recall@20 | MRR |
|---|---:|---:|---:|---:|
| hockey | 90 | 81 | 90,00% | 0,5763 |
| world_development_indicators | 27 | 23 | 85,19% | 0,5054 |
| shakespeare | 35 | 30 | 85,71% | 0,3233 |
| food_inspection | 23 | 22 | 95,65% | 0,7170 |
| computer_student | 28 | 22 | 78,57% | 0,3665 |
| music_tracker | 19 | 12 | 63,16% | 0,3324 |

**Interpretazione.** La Recall@20 replica i risultati di Riccardo in entrambi gli split. Passare da 20 a 30 recupera 38 query sul dev, di cui 11 nel sottoinsieme. L’esperimento adattivo dovrà misurare quanti di questi recuperi conserva a parità di budget medio. Le percentuali aggregano i singoli turni, senza mediare le percentuali dei domini.

**Tre discrepanze negli identificativi.** Dei 114 insuccessi a K=20 sul dev, 111 hanno la gold oltre la posizione 20. In due casi di `genes` e uno di `world` il nome annotato coincide con la funzione Python ma differisce dall’`operation_id` esposto. In `genes` compare `pct` al posto di `percentage` e in `world` il nome termina con `low_life` anziché `low_life_expectancy`. I tre casi restano nel denominatore, con hit e reciproco del rango pari a zero. Nessun alias applicato. Un’eventuale analisi con alias dovrà essere separata.

### S1.2 — Riproduzione della baseline offline

Dalla radice del clone, con l’ambiente Python attivo, servono NumPy, Sentence Transformers, il modello MiniLM già in cache e i file di train dei domini dev. I due script leggono lo split dalla repository. Il primo estrae i metadati senza interrogare il database. Il secondo confronta il ranking con lo shortlister originale e calcola le metriche.

```bash
python scripts/extract_tool_catalogs.py
python scripts/eval_minilm_baseline.py
```

Per impostazione predefinita i risultati sono in `output/member3/`, esclusa da Git. I cataloghi sono in `catalogs/`, i ranghi e i coseni in `scores_dev.csv`, le metriche e gli identificativi mancanti in `baseline_dev.json`. Per cambiare destinazione passare lo stesso `--output-dir` a entrambi gli script. Per i dati in un altro percorso usare `--data-dir` nel secondo.

**Verifica locale.** Esecuzione da una directory esterna al clone, su macOS con CPU e destinazione temporanea. I 32 cataloghi, il riepilogo JSON e il CSV con 208.247 coppie domanda–API sono identici byte per byte ai file di riferimento. Per i grandi JSON il lettore presuppone il formato IBM con UUID iniziale e un turno per esempio.

## S2 — Collegamento con i lavori del gruppo

### Nello · Comprensione della domanda

Il [report del parser, R09](https://github.com/Jacopown/vakra/blob/fa3be6e/docs/nello_query_parser_report.md) confronta regole, LLM e parser ibrido. Sul dev, Hybrid v3 con Qwen2.5-7B produce JSON conformi nel 100% dei casi. L’accuratezza sull’operazione è 87,97%. La recall dei parametri è 82,19% sui valori espliciti e 72,63% sul totale. Il gruppo ha verificato anche le etichette automatiche delle operazioni su 64 esempi annotati manualmente.

Nella [fase S6 di Nello](https://github.com/Jacopown/vakra/blob/8a8fbdf/docs/nello_query_parser_report.md), la funzione `score_tools_with_parsed_query` aggrega operazione (40%), numero di parametri (30%), tipi (15%) e sovrapposizione lessicale (15%). Con Hybrid v3 e peso del parser 0,40 prima del taglio, Nello riporta Recall@20 del 97,02% sul dev. Il suo esperimento usa una normalizzazione min-max del ranking di partenza. La nostra fusione usa i punteggi già normalizzati forniti dagli scorer.

### Riccardo · Retrieval semantico e lessicale

Il [report v2 di Riccardo](https://github.com/Jacopown/vakra/blob/74c57d0/docs/riccardo_scorers_report.md) valuta BGE-base con prefisso sulla query e testo delle API rivisto. I risultati dei colleghi servono come riferimenti. La replica locale completa riguarda per ora solo MiniLM originale.

| Configurazione | Recall@20 su 222 | Recall@20 su 1.546 |
|---|---:|---:|
| MiniLM originale | 85,59% | 92,63% |
| BGE-base v2 con query naturale | 91,89% | 94,95% |
| BGE-base v2 con query arricchita dal parser a regole | 91,89% | 96,05% |

Nel sottoinsieme il punteggio a K=20 resta uguale dopo l’arricchimento. Sul dev completo aumenta di 1,10 punti percentuali. Nelle nostre prove separeremo l’arricchimento del testo dal contributo numerico del parser.

## S3 — Caso reale di hockey e ipotesi di matching

Quarta domanda, UUID `308738b8195d-685483bbee95`, turno 0.

> List all goalies from year 2000 to 2010 for team COL. State their given name, height, weight and age of today.

Predizione effettiva di `RuleBasedQueryParser` nella prova di integrazione.

```json
{
  "operation": "list",
  "target_output": ["goalies"],
  "params": [
    {"hint": "year", "value": 2000, "type": "int"},
    {"hint": "end_year", "value": 2010, "type": "int"},
    {"hint": "team", "value": "COL", "type": "str"}
  ]
}
```

Il parser individua squadra e anni, ma in `target_output` non elenca gli attributi richiesti. Il ruolo iniziale del 2000 si ricava dal contesto. La tabella seguente è un’analisi manuale.

Per ogni API si confrontano gli elementi di `params` con i campi di `inputSchema.required`, usando anche le descrizioni in `properties`. Esempio per `get_goalie_details`:

| Valore nella domanda | Campo API | Descrizione dello schema | Perché è compatibile |
|---|---|---|---|
| team = COL | tm_id | Team ID | Stringa che identifica la squadra |
| year = 2000 | start_year | Start year | Intero, estremo iniziale |
| end_year = 2010 | end_year | End year | Intero, estremo finale |

Gli anni hanno lo stesso tipo. Per distinguerli serve il loro ruolo nella domanda. Una corrispondenza uno a uno evita di riutilizzare lo stesso valore per entrambi gli estremi.

| Posizione reale MiniLM | API | Coseno grezzo | Lettura manuale dei parametri |
|---:|---|---:|---|
| 1 | get_goalie_details | 0,7481 | 3 su 3 compatibili |
| 2 | get_goalies_names_team_year | 0,7448 | Squadra compatibile. Un solo anno non rappresenta l’intervallo richiesto |
| 3 | get_goalie_details_by_year_height | 0,7179 | Manca max_height. L’altezza è un risultato richiesto, non un limite |
| 5 | get_goalies_by_year_range_and_team_count | 0,6822 | 2 su 3 compatibili. Manca min_teams, il numero minimo di squadre |

Per il quinto candidato, `COL` identifica una squadra e non fornisce un conteggio. Le due date sono già assegnate. La frazione mancante è 1/3. Per il primo è 0. La gold, consultata per verifica, è già prima. Il caso illustra il metodo e non misura un guadagno. Anche il segnale di operazione da solo qui distingue poco, perché diverse API restituiscono liste.

### S3.1 — Prova di integrazione su una domanda

Abbiamo caricato temporaneamente gli [scorer v2 di Riccardo](https://github.com/Jacopown/vakra/blob/74c57d0/agents/custom/scorers.py), che restano sul suo branch. Con `BAAI/bge-base-en-v1.5` su CPU, BM25 v2 e il punteggio strutturato del parser a regole, `get_goalie_details` risulta prima su 206 API con score 0,9164. Abbiamo verificato che la shortlist di 20 elementi coincide con le prime 20 posizioni del ranking completo. La gold era già prima con MiniLM. Il test dimostra l’integrazione su un esempio, senza stimare un miglioramento o confrontare direttamente il coseno con lo score fuso.

## S4 — HybridShortlister v1 e controlli di ablation

Il [modulo](../agents/custom/hybrid_shortlister.py) riceve funzioni di scoring esterne, allinea i punteggi per nome e verifica che coprano il catalogo con valori in [0,1]. `score_all` conserva tutti i punteggi. `shortlist` applica K fisso, riserva i tool `query_*` e mantiene l’ordine del catalogo a parità di score.

- `R = α × embedding + (1 − α) × BM25`
- `S = (1 − β) × R + β × parser`

| Parametro Python | Default | Uso |
|---|---|---|
| `alpha` | Obbligatorio | 0 per solo BM25 e 1 per solo embedding nella parte R |
| `parser_weight` (β) | 0 | Attiva il contributo numerico se positivo e con `parser_scorer` configurato. Con `parsed_query=None` si usa R |
| `enrich_retrieval` | `False` | Passa il JSON agli scorer quando abilitato. Il loro effettivo utilizzo dipende dalla configurazione degli scorer |
| `top_k` | 20 | Numero di API nella shortlist fissa |

La prova S3.1 usa `alpha=5/7`, `parser_weight=0.3` ed `enrich_retrieval=False`. I pesi effettivi sono 50% embedding, 20% BM25 e 30% parser. Sono valori di prova. Il runner resta invariato e i flag CLI di integrazione sono da concordare. Per la baseline si usa il ToolShortlister originale.

I [9 test unitari](../tests/unit/test_hybrid_shortlister.py) su dati sintetici sono superati. Si possono ripetere con:

```bash
python -m unittest discover -s tests/unit -p test_hybrid_shortlister.py
```

## S5 — Prossimi esperimenti

Il punteggio di Nello incorpora già operazione e compatibilità dei parametri. Per isolare un’eventuale penalità aggiuntiva, disattivare il segnale sovrapposto nella configurazione di controllo.

1. **Complementarità.** Su dev_ablation misurare per ogni coppia embedding–BM25 le query recuperate da entrambi, da uno solo o da nessuno a K=20.
2. **Fusione.** Usare score normalizzati in [0,1] e calcolare `S = α × embedding + (1 − α) × BM25`. Provare separatamente MiniLM e BGE con α pari a 0, 0,25, 0,5, 0,75 e 1. Lasciare il parser disattivato.
3. **Parametri.** Confrontare nomi esatti, nomi normalizzati e compatibilità di ruolo, descrizione e tipo. Per ogni obbligatorio distinguere compatibile, mancante e incerto. Penalizzare solo le mancanze chiare con `S × (1 − λ × mancanti / obbligatori)`. Con zero obbligatori, schema assente o parser disattivato lasciare S invariato. Registrare i casi incerti a parte.
4. **Operazione e posizione.** Aggiungere separatamente il segnale di operazione e confrontare con la sola penalità. Tenere separati l’arricchimento della query a monte, il punteggio sull’intero catalogo e il riordino della Top-20. Riordinare gli stessi 20 strumenti può cambiare MRR ma non Recall@20.
5. **K adattivo.** Confrontare soglia assoluta, relativa e salto tra score consecutivi con K fisso 5, 10, 20, 30. Registrare copertura, MRR, K medio, token e latenza. Confrontare anche a parità di budget medio.
6. **Integrazione.** Con Jacopo e Alessio misurare accuracy e groundedness a parità di retry e bypass. Tenere l’espansione della shortlist durante ReAct come esperimento separato.

Prima della valutazione finale congelare configurazione e soglie. Per ogni prova annotare commit, split, modello, normalizzazione, input del parser, pesi, costi e query perse o recuperate rispetto al controllo.
