import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT=Path(r'D:\finance\model\StockMixer+llm\StockMixer')
sys.path.insert(0,str(PROJECT))
script=Path(__file__).with_name('16_check_news_pipeline.py')
if not script.exists():script=PROJECT/'scripts/16_check_news_pipeline.py'
spec=importlib.util.spec_from_file_location('diagnostic',script)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


class CompletionTests(unittest.TestCase):
    def fixture(self, root, pending=0, completed=1, review=1):
        batch=root/'batch';out=root/'output';out.mkdir()
        def put(rel, value):
            path=batch/rel;path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(json.dumps(value),encoding='utf-8')
        total=pending+completed+review
        progress={'pending':pending,'processed':completed+review,'status_counts':{'completed':completed,'needs_review':review}}
        put('run.json',{'total':total,'fingerprint':'fixed','classification_contract':'dictionary-scope-replacement-1'})
        put('progress.json',progress);put('live_progress.json',progress);put('acceptance.json',{'passed':True})
        put('analysis/sid.json',{'status':'completed','fingerprint':'fixed','audit':{'llm_inferred_at':'now'}})
        put('adapted/data/US/sid.json',{'source_id':'sid'})
        put('adapted/audit/sid.json',{'classification_contract':'dictionary-scope-replacement-1','llm_inferred_at':'now'})
        put('adapted/evidence/sid.json',{'proof':'fixture'})
        return batch,out

    def test_complete_batch_with_excluded_review_is_not_partial(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name).resolve();batch,out=self.fixture(root)
            _,info=module.freeze_export(batch,out,True)
            self.assertFalse(info['partial']);self.assertEqual(info['excluded_review_articles'],1)
            self.assertEqual(info['frozen_exported_articles'],1)

    def test_missing_completed_export_is_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name).resolve();batch,out=self.fixture(root,completed=2)
            with self.assertRaisesRegex(ValueError,'not all been exported'):
                module.freeze_export(batch,out,True)

    def test_canonical_global_mirror_is_frozen_and_pinned(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name).resolve();batch,out=self.fixture(root)
            mirror=batch/'adapted/data/GLOBAL/sid.json';mirror.parent.mkdir(parents=True)
            mirror.write_bytes((batch/'adapted/data/US/sid.json').read_bytes())
            _,info=module.freeze_export(batch,out,True)
            self.assertEqual((out/'frozen_producer/data/GLOBAL/sid.json').read_bytes(),mirror.read_bytes())
            self.assertIn(str(mirror),info['source_files_sha256'])

    def test_pending_corpus_remains_partial(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name).resolve();batch,out=self.fixture(root,pending=1)
            _,info=module.freeze_export(batch,out,False)
            self.assertTrue(info['partial'])

    def test_report_accepts_finished_progress_field(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name).resolve();batch,out=self.fixture(root)
            _,info=module.freeze_export(batch,out,True)
            rows=[{'dataset':dataset,'channel':channel,'split':phase,'mapped_unique_articles':0,'valid_price_label_cells':0}
                  for dataset in ('NASDAQ','NYSE','SP500') for channel in ('company','industry','market')
                  for phase in ('train','validation','test')]
            module.write_report(out,None,{'frozen':info,'rows':rows,'datasets':{}},None)
            self.assertIn('已处理 2 篇',(out/'REPORT.md').read_text(encoding='utf-8'))


if __name__=='__main__':unittest.main(verbosity=2)
