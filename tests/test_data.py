import csv
import json
import tempfile
import unittest
from pathlib import Path
from src.data import read_jsonl,load_qrels,validate
from scripts.prepare_data import prepare
from scripts.annotation import export_judgments

class TestData(unittest.TestCase):
    def test_prepare_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp); src=p/'snapshot.json'
            rows=[{'id':str(i),'title':f'title {i}','abstract':'abstract','categories':'cs.LG' if i<9 else 'math.NT','versions':[{'created':'Mon, 1 Jan 2024 00:00:00 GMT'}]} for i in range(12)]
            src.write_text('\n'.join(map(json.dumps,rows)))
            prepare(src,p/'first.jsonl',5); prepare(src,p/'second.jsonl',5)
            self.assertEqual((p/'first.jsonl').read_bytes(),(p/'second.jsonl').read_bytes())
            self.assertEqual(len(read_jsonl(p/'first.jsonl')),5)
            self.assertTrue(all(int(x['doc_id'])<9 for x in read_jsonl(p/'first.jsonl')))
            self.assertTrue((p/'first.manifest.json').exists())
    def test_annotation(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp); source=p/'pool.tsv'; dest=p/'qrels.tsv'
            source.write_text('query_id\tdoc_id\trelevance\nq1\td1\t\n')
            with self.assertRaises(ValueError): export_judgments(source,dest)
            source.write_text('query_id\tdoc_id\trelevance\nq1\td1\t2\n')
            self.assertEqual(export_judgments(source,dest),{'q1':{'d1':2}})
    def test_validation(self):
        with self.assertRaises(ValueError): validate({'d':'text'},[{'query_id':'q','text':'x','split':'dev'}],{'q':{'absent':2}},1,1,1)
