import json
import tempfile
from pathlib import Path
import unittest
from b6core import POLICY,eval_seed,validate_scores,metrics,write_json,train_config,run_key
from make_data import last_box,normalize,grams,near
from analyze import paired

class DataContracts(unittest.TestCase):
    def test_balanced_final_box(self):
        self.assertEqual(last_box(r'old \boxed{1}; final \boxed{\frac{2}{3}}'),r'\frac{2}{3}')
        self.assertIsNone(last_box(r'\boxed{unfinished'))
    def test_dedup(self):
        self.assertEqual(normalize('Ａ  +\n B'),'A + B')
        x=grams('Find the integer solution of x + 3 = 12.')
        self.assertTrue(near(x,x));self.assertFalse(near(x,grams('Completely different short item')))
    def fixture(self):
        data=[{'unique_id':'a'},{'unique_id':'b'}];records=[]
        for index,row in enumerate(data):
            for draw in range(4):records.append(dict(id=row['unique_id'],draw=draw,seed=eval_seed(index,draw),
                correct=draw<index+1,variant='sft',benchmark='math',budget=4096,sampling=POLICY,prompt='same'))
        return data,records
    def test_sampling_complete_and_duplicates(self):
        data,records=self.fixture()
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'scores.jsonl';path.write_text('\n'.join(json.dumps(r) for r in records))
            groups=validate_scores(path,data);self.assertEqual(metrics(groups)['pass@1'],3/8)
            records[-1]=records[-2]
            path.write_text('\n'.join(json.dumps(r) for r in records))
            with self.assertRaises(ValueError):validate_scores(path,data)
    def test_paired_question_interval(self):
        data,records=self.fixture()
        g={x['unique_id']:{r['draw']:r for r in records if r['id']==x['unique_id']} for x in data}
        result=paired(g,g,repeats=100)
        self.assertEqual(result['difference_pp'],0);self.assertEqual(result['ties'],2)
        self.assertEqual(result['question_bootstrap_95ci_pp'],[0.,0.])
    def test_exclusive_and_run_keys(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'a.json';write_json(path,{'a':1},exclusive=True)
            with self.assertRaises(FileExistsError):write_json(path,{'a':2},exclusive=True)
        self.assertNotEqual(run_key(train_config('B2',42,.1)),run_key(train_config('B2',42,.25)))
        self.assertIn('SMOKE',run_key(train_config('B2',42,.1,smoke=True)))

if __name__=='__main__':unittest.main()
