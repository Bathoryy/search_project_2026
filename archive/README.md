**Для запуска 500k сначала прочитайте [START_RU.md](START_RU.md).**

# ResearchSearch

Поиск научных статей по названию и аннотации из arXiv: классический, плотный, нейросетевой разреженный и гибридный поиск, переранжирование и приближённые индексы. Финальный проект Deep Learning for Search.

## Запуск

Python 3.10–3.13, GPU CUDA (для основного прогона), интернет для моделей. Установить зависимости:

```bash
pip install -r requirements.txt
python run.py --device cuda --snapshot /path/to/arxiv-metadata-oai-snapshot.json
```

Если `--snapshot` не указан, скрипт попытается скачать датасет `Cornell-University/arxiv` через kagglehub. На Kaggle проще подключить только этот датасет и импортировать `ResearchSearch-500k.ipynb`. Включить GPU и Internet, Run All. Для CPU используется `--device cpu`, но локальная LLM на CPU будет медленной. Предобученные нейросети не дообучаются. KMeans обучает центроиды ANN, Qwen выставляет оценки релевантности.

По умолчанию запускается полный эксперимент, а не smoke-тест. В `configs/default.yaml` размер основной выборки 500000 и верхняя граница отдельного корпуса масштабирования 500000. Для основного корпуса требуется не менее 500000 подходящих статей; если версия датасета меньше, используйте более свежий snapshot либо явно измените размер и укажите это в отчёте. Для масштабирования автоматически используется максимум доступных подходящих статей, без дублирования. Размеры вложенных выборок: 10000, 50000, 100000, 250000, 500000 (либо ближайший доступный максимум).

После первого полного запуска повторить оценку на сохранённой разметке и выбранной конфигурации можно командой:

```bash
python reproduce.py --config results/effective.yaml
```

Для поиска:

```bash
python app.py --config results/effective.yaml --system final
python app.py --config results/effective.yaml --system final --query "efficient neural network compression"
```

Система принимает произвольные запросы и выводит ID, score, заголовок и ссылку на arXiv. В `--system` можно использовать имена из итоговой таблицы. Пустая строка завершает интерактивный режим. При повторном запуске восстанавливаются эмбеддинги, ANN, оценки судьи и cross-encoder. Для эксперимента с другой конфигурацией используйте новую директорию `data` с копией `query_candidates.jsonl` и новую директорию `output`. Манифест запрещает смешивать разные корпус, запросы и конфигурации.

## Данные и benchmark

Источник: https://www.kaggle.com/datasets/Cornell-University/arxiv. Отбираются публикации с датой первой версии 2010–2025 включительно и хотя бы одной категорией из списка cs.LG, cs.CL, cs.IR, cs.AI, cs.CV, cs.NE, stat.ML, cs.RO, cs.SD, cs.MM. Один документ = `title + '\n' + abstract`. Публикации выбираются детерминированно по SHA256 от seed и arXiv ID. Основной корпус — первые 500000 по приоритету, масштабируемый корпус — вложенная выборка до 500000. Сохраняются исходные ID, даты, категории, авторы, ссылки и checksum исходного snapshot. Полные тексты статей не требуются. Условия исходного датасета и материалов следует соблюдать, архив не распространяет исходный корпус.

`data/query_candidates.jsonl`: 150 предложенных информационных потребностей на английском, шесть типов по 25 запросов, 50 Dev / 100 Test. Это LLM-предложенные, а не пользовательские логи. Seed 20260605. Запросы фиксируются до поиска; результаты Test не участвуют в выборе параметров.

Сначала BM25 top-10 для всех запросов и оценка 0/1/2, CP2 сохраняется до построения нейросетевых индексов. Далее последовательно расширяется пул Dev при подборе BM25, энкодера, fusion, reranking и nprobe. На каждом этапе кандидаты оцениваются на общем пуле этапа. После фиксации конфигурации строится окончательный пул top-10 всех сравниваемых систем для Dev и Test. Первоначальные оценки не переписываются.

Правила судейства: 0 — не относится к информационной потребности; 1 — полезная, но частичная или смежная статья; 2 — непосредственно отвечает центральному запросу и существенным ограничениям. Оценивается только содержание названия и аннотации. Ранжировщик, score и позиция судье не сообщаются. Qwen2.5-7B-Instruct (4-bit NF4 на CUDA) выставляет оценку по максимуму трёх logits цифр; кэш сохраняется после каждого батча. Qwen2.5-3B-Instruct независимо оценивает случайные 15% пар по каждому запросу. Сохраняются agreement, quadratic weighted kappa, confusion matrix и расхождения. Первичные оценки остаются неизменными. Судьи одной модельной семьи; согласованность не является доказательством истинной релевантности. LLM-разметка не заменяет человеческую ground truth, и её допустимость для оценки проекта следует подтвердить у преподавателя. Файлы `qrels_initial.tsv`, `qrels.tsv`, `annotation_manifest.json` и `judge_audit.json` фиксируют процедуру.

## Архитектура

```
                   Query
                 /       \
             BM25        Dense / IVF-PQ
                 \       /
                  Fusion
                    |
                Cross-Encoder
                    |
                   Top-k
```

Дополнительно SPLADE — отдельный первичный ретривер и hybrid SPLADE+dense; ColBERT — MaxSim reranking тех же кандидатов, что и exact hybrid. ColBERT не строит отдельный полнотекстовый токенный индекс, это сравнение способов scoring на кандидатах. Все нейросети предобучены. Поисковый индекс, формулы BM25/fusion/метрик, PQ-коды, IVF, ADC, MaxSim и sparse scoring реализованы в проекте. sklearn KMeans используется только для кластеризации; нет FAISS, HNSWlib, rank_bm25 или готовой векторной базы.

## Эксперименты

| Эксперимент | Настройки |
|---|---|
| E0 CP2 | исходный BM25 на первоначальных qrels |
| E1 Основное сравнение | BM25, dense, hybrid, BM25+CE, dense+CE, hybrid+CE, convex, hybrid+ANN, final, SPLADE, SPLADE+dense, hybrid+ColBERT; дополнительно tuned BM25 и альтернативный fusion при соответствующем выборе |
| E2 BM25 | 5 комбинаций k1/b × title weights 0, .5, 1 |
| E3 Encoders | MiniLM, BGE-small, E5-small |
| E4 Fusion | RRF c=10/30/60/100, convex alpha=.1/.25/.5/.75/.9, adaptive |
| E5 Reranking | depth=10/20/50/100, отдельное измерение latency без кэша |
| E6 Ablation | без CE, exact вместо ANN, без dense, без BM25, альтернативный fusion |
| E7 Significance | paired sign-flip test и bootstrap CI на Test |
| E8 Query types | 6 типов; 5 худших запросов с позициями документов до/после этапов |
| E9 ANN | Flat/IVF/PQ/IVF-PQ, nprobe=1/4/8/16/32/64 |
| E10 Centroids | IVF nlist=128/256/512/1024, nprobe sweep |
| E11 Compression | m=8/16/32/64, ks=16/64/256, последовательные PQ и IVF-PQ sweeps |
| E12 Scaling | вложенные подвыборки до 500K, четыре индекса, recall/work/memory/time |
| E13 Judge audit | Qwen 7B против Qwen 3B на случайных 15% оценок |

Подбор последовательный, не полный декартов перебор. Итоговый каскад фиксирует лучший на Dev BM25 variant, dense encoder, fusion, depth и nprobe. На Test не перенастраивается. Значения из отдельных этапов Dev не сравниваются между собой напрямую, поскольку пулы расширяются. Дополнительные SPLADE/ColBERT не выбираются по Test для изменения final. Если один из них окажется лучше, это фиксируется как наблюдение, а не как новая настройка.

## Формулы и измерения

BM25: `IDF=log(1+(N-df+0.5)/(df+0.5))`; уникальные токены запроса, lowercase word tokenizer. `TF*(k1+1)/(TF+k1*(1-b+b*dl/avgdl))`. Baseline k1=1.2, b=.75. Title variant = body BM25 (title+abstract) + w × отдельный BM25 по title. Dense: L2-нормализация и dot product; BGE query instruction, E5 query/passage prefixes. RRF = sum 1/(c+rank); convex = min-max нормализация каждой выдачи, отсутствующий score=0, вес первой выдачи alpha; adaptive alpha=clip(.2+.65×mean(IDF)/max(1,log(1+N)),.15,.85). Cross-encoder переранжирует голову выдачи, хвост сохраняет прежний порядок. SPLADE: max по непустым токенам от log(1+ReLU(MLM logits)), top-128 document / top-64 query, sparse dot product. ColBERT: Q/D markers, query mask augmentation, L2 token embeddings, max cosine по токенам документа и сумма по токенам запроса; пунктуация и padding документа исключены.

nDCG@10: gain=2^rel−1, discount=log2(rank+1); AP и RR на выдаче до 100 (при релевантности rel>0), recall@10 относительно известных положительных qrels, Judged@10 отражает покрытие. Неразмеченные документы считаются 0; MAP@100 не является исчерпывающим MAP по всему корпусу. Paired sign-flip: 10000 повторов, двусторонний p-value с поправкой +1; bootstrap CI по запросам. Значимость относится к proxy labels, а не к человеческой оценке.

IVF: KMeans по L2-нормализованным векторам, nearest centroids и exact dot product внутри списков. PQ: разбиение на m равных подпространств, KMeans с ks центроидами и ADC по squared L2. IVF-PQ: PQ по остаткам относительно coarse centroid, ADC запроса минус centroid. Для больших корпусов центроиды обучаются на фиксированной случайной подвыборке, затем кодируются все векторы. Коды хранятся uint8 даже при ks<256; выигрыш ks<256 — в codebook и времени, а не в побитовом сжатии самих кодов. ANN Recall@10 = |approx∩exact|/10. Work — число просмотренных векторов, не FLOPs. Memory — массивы индекса без общего массива идентификаторов, Python overhead и моделей. p50/p95 ANN измеряются без query encoding. End-to-end latency после прогрева одного запроса, кэши энкодера/reranker выключены; Dev tuning timings кэшированные, отдельный reranking sweep измеряется без них. Хранятся версии библиотек, GPU, конфигурация, SHA256 корпуса/запросов/qrels и ревизии моделей.

## Структура

- `src/`: data, inverted_index, bm25, embeddings, dense, fusion, reranker, pipeline, metrics, statistics, evaluation, cache, splade, colbert.
- `src/ann/`: Flat, IVF, PQ, IVF-PQ, serialization cache.
- `scripts/`: corpus preparation, queries, pooling, annotation, judge, audit, auto pipeline.
- `experiments/`: baseline, retrieval, selection, encoders, fusion, reranking, ablations, ANN, scale, error analysis.
- `configs/default.yaml`: полная конфигурация; `data/query_candidates.jsonl`: фиксированный benchmark запросов.
- `tests/`: математические тесты и два сквозных сценария; `notebooks/`: EDA, анализ, Kaggle.
- `report/`: генерация отчёта, `app.py`: CLI, `run.py`: весь процесс, `reproduce.py`: воспроизведение измерений.

## Артефакты

`results/effective.yaml`, `baseline_cp2.json`, `baseline_cp2_reproduced.json`, `selection.json`, `judge_audit.json`, `results.json`, `results.csv`, `ann_extended.csv`, `ann_extended.json`, `report.md`, `report.pdf`, `architecture.png`, `retrieval.png`, `ann.png`, `scaling.png`. В `results.json` содержатся per-query rankings/metrics, групповые метрики, все Dev sweeps, абляции, significance, пять ошибок и metadata. Файлы `data/` содержат сформированный benchmark и кэши.

Если Kaggle завершит сессию по лимиту, сохраните рабочую папку `research-search/data` и `research-search/results` как outputs (Save Version или скачивание). Подключите эти outputs как отдельный dataset следующего запуска; ноутбук умеет копировать их из `/kaggle/input`. Обновлять ZIP проекта и менять конфигурацию между попытками не нужно. Кэши документов сохраняются блоками, LLM-метки батчами, ANN-индексы отдельными конфигурациями. Полная длительность зависит от GPU, размера snapshot, длины аннотаций и фактического пула; один сеанс не гарантирован.

## Проверка

```bash
python -m unittest discover -s tests -v
python -m tests.smoke
```

Модульные тесты и полный workflow проверяются на синтетических данных. Это не результаты исследования. Доступ к настоящим весам и арXiv snapshot в среде разработки отсутствовал, поэтому первый реальный запуск происходит на GPU. Нельзя утверждать, что прирост качества или статистическая значимость достигнуты, пока не получены реальные результаты. Автоматический PDF содержит измерения и rank diagnostics, но содержательные выводы и защиту необходимо проверить после запуска. Для демонстрации команды запросы вводятся в CLI.

Условия: https://levshaazz.github.io/deep-learning-for-search-summer-2026/en/assignments/project-search/
