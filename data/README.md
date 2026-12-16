Источник — [Cornell University, arXiv](https://www.kaggle.com/datasets/Cornell-University/arxiv). В корпусе метаданные, заголовки и аннотации. Правила отбора находятся в prepare500.py и scripts/prepare_data.py, профиль и хеши в profile500.json. Для сборки исходных файлов выполните из корня `python prepare.py --scale`.

150 запросов созданы с помощью ИИ, 50 Dev и 100 Test. qrels_initial.tsv и qrels.tsv содержат автоматические оценки. Ручная оценка 30 дополнительных запросов находится в ../human/labels.tsv и хранится отдельно.
