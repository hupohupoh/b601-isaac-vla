import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from pi05_gpu_guard import choose_zero_util, choose_for_vram, required_gpu_count, NoIdleGPU

class SharedLaunchTests(unittest.TestCase):
    def row(self,index,util,used=8000):return dict(index=index,uuid='GPU-test-'+str(index),utilization=util,total_mib=81920,used_mib=used)
    def test_default_still_requires_zero(self):
        with self.assertRaises(NoIdleGPU):choose_zero_util([self.row(0,2)])
    def test_authorized_threshold_excludes_five_percent(self):
        self.assertEqual(choose_zero_util([self.row(0,4)],max_util=4)['index'],0)
        with self.assertRaises(NoIdleGPU):choose_zero_util([self.row(0,5)],max_util=4)
    def test_lowest_compute_preferred_and_memory_gate_remains(self):
        rows=[self.row(0,4,1000),self.row(1,2,15000),self.row(2,0,70000)]
        self.assertEqual(choose_zero_util(rows,max_util=4)['index'],1)
    def test_vram_selection_allows_shared_and_scales_to_two_gpus_above_80gb(self):
        self.assertEqual(required_gpu_count(13.5), 1)
        self.assertEqual(required_gpu_count(96.0), 2)
        rows=[self.row(4,0,59419)]
        self.assertEqual(choose_for_vram(rows, 13.5, headroom_gb=2.0)[0]['index'], 4)
        with self.assertRaises(NoIdleGPU):
            choose_for_vram(rows, 25.0, headroom_gb=2.0)

if __name__=='__main__':unittest.main()
