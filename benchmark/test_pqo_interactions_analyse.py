import unittest
from fractions import Fraction
from pqo_interactions_analyse import contrasts,bootstrap

class ContrastTests(unittest.TestCase):
    def cells(self,values):
        return {f'{k}_64':{'candidate_hits':v} for k,v in zip(('FF','FQ','QF','QQ'),values)}

    def test_additive_effect_has_zero_interaction(self):
        result,_=contrasts(self.cells([[10,9],[8,7],[9,8],[7,6]]),64)
        self.assertEqual(result['construction_float'],Fraction(-1,10))
        self.assertEqual(result['construction_pq'],Fraction(-1,10))
        self.assertEqual(result['interaction'],0)

    def test_diagonal_equality_can_hide_interaction(self):
        result,tuples=contrasts(self.cells([[8,8],[9,9],[7,7],[8,8]]),64)
        self.assertEqual(result['interaction'],0)
        result,tuples=contrasts(self.cells([[8,8],[9,9],[8,8],[8,8]]),64)
        self.assertEqual(result['interaction'],Fraction(-1,10))
        self.assertEqual(bootstrap(tuples,reps=20)['interaction'],[-.1,-.1])

    def test_reject_unpaired_query_vectors(self):
        with self.assertRaises(ValueError):contrasts(self.cells([[1],[1,2],[1],[1]]),64)

if __name__=='__main__':unittest.main()
