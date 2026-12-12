import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from extra_features import build_extra,EXTRA_NAMES
from features import NUMERIC


class ExtraFeatureTests(unittest.TestCase):
    def test_order_and_target_independence(self):
        rows=[]
        for title,price,location in [('Колеса r16 зимние',100,1),('Колесо R15',200,2),('Шины R16',400,1)]:
            row={name:'1' for name in NUMERIC}
            row.update(query='колёса r16',title=title,price=str(price),location_id=str(location),target='3')
            rows.append(row)
        values=build_extra(rows)
        order=[2,0,1]
        changed=[{**rows[i],'target':'0'} for i in order]
        np.testing.assert_allclose(build_extra(changed),values[order],rtol=1e-5,atol=1e-6,equal_nan=True)
        self.assertEqual(values.shape,(3,len(EXTRA_NAMES)))
        self.assertEqual(values[0,EXTRA_NAMES.index('all_query_numbers_match')],1)
        self.assertEqual(values[1,EXTRA_NAMES.index('all_query_numbers_match')],0)
        self.assertEqual(values[0,EXTRA_NAMES.index('location_search_share')],np.float32(2/3))

    def test_empty_text_and_missing_numerics(self):
        row={name:'' for name in NUMERIC}
        row.update(query='',title='')
        result=build_extra([row])
        self.assertFalse(np.isinf(result).any())
        self.assertEqual(result[0,EXTRA_NAMES.index('bm25_words')],0)

if __name__=='__main__':
    unittest.main()
