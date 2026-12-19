import unittest
import numpy as np
from compare_hybrids import (FINE,cell_ids,exceptions,fresh,hybrid_blob,
                             hybrid_queries)


class HybridChecks(unittest.TestCase):
    def test_metadata_and_mass_fit_exact_budget(self):
        x,y,rare,box=fresh("isolated_hot",16000,211)
        mask,ex=exceptions(x,y)
        self.assertLessEqual(len(ex),27)
        self.assertEqual(mask.sum(),sum(row[1] for row in ex))
        self.assertTrue(np.isclose(y[mask].sum(),sum(row[2] for row in ex)))
        q=np.array([[0,0,1,1],[0,0,.5,1],[.5,0,1,1],box])
        for kind in ("grid_protected","gravity_protected"):
            for B in (8216,32792):
                with self.subTest(kind=kind,B=B):
                    blob=hybrid_blob(x,y,B,kind,mask,ex)
                    self.assertEqual(len(blob),B)
                    z=hybrid_queries(blob,q)
                    self.assertTrue(np.allclose(z[0],(len(x),y.sum())))
                    self.assertTrue(np.allclose(z[0],z[1]+z[2]))
                    self.assertTrue(np.all(z>=0))

    def test_alignment_captures_exception_inside_one_exact_fine_cell(self):
        x=np.array([[.999,.999],[.995,.995],[.12,.17],[.16,.2]])
        y=np.array([10,5,1,2.])
        mask=np.array([True,True,False,False])
        ex=[(FINE**2-1,2,15.)]
        self.assertEqual(cell_ids(x,FINE)[:2].tolist(),[FINE**2-1]*2)
        # Put the other rows outside the exception. Both formats must answer this aligned pocket.
        # A small coarse grid is enough for this exact partition test.
        blob=hybrid_blob(x,y,24+20+16*4,"grid_protected",mask,ex)
        q=np.array([[63/64,63/64,1,1],[0,0,1,1]])
        self.assertTrue(np.allclose(hybrid_queries(blob,q),[[2,15],[4,18]]))


if __name__=="__main__":
    unittest.main()
