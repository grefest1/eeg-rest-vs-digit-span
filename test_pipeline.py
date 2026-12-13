import unittest
import numpy as np
from eeg_pipeline import CHANNELS, BANDS, features, synthetic, evaluate

class PipelineTests(unittest.TestCase):
    def test_alpha_dominates_clean_ten_hz_signal(self):
        t=np.arange(1000)/250
        w=np.tile(np.sin(2*np.pi*10*t),(2,len(CHANNELS),1))
        x=features(w,250).reshape(2,len(CHANNELS),len(BANDS))
        np.testing.assert_array_equal(x.argmax(axis=-1),np.ones((2,len(CHANNELS))))
    def test_baseline_and_recording_level_output(self):
        x,y,g=synthetic()
        out=evaluate(x,y,g)
        self.assertEqual(out["Prior baseline"]["balanced_accuracy"],.5)
        for result in out.values():
            self.assertEqual(np.array(result["confusion_matrix"]).sum(),2*len(set(g)))
            self.assertEqual(len(result["fold_scores"]),4)
    def test_rejects_unpaired_design(self):
        x,y,g=synthetic()
        keep=~((g==g[0])&(y==1))
        with self.assertRaises(ValueError): evaluate(x[keep],y[keep],g[keep])
if __name__=="__main__": unittest.main()
