"""Original profile art constraints and warm allocator pressure regression."""
from pathlib import Path
from types import SimpleNamespace
import json
import unittest
from character_profiles import profile_ids, profile_prompt
from composition_draft import make_draft, PROFILE_PALETTES
from local_engine import EngineConfig, LocalEngine, bounded_prompts
from test_studio_1021 import PressureCuda
from test_graphics_generation import Factory, FakeGenerator
from test_studio_1010 import Tok

class TrimCuda(PressureCuda):
    def __init__(self):
        super().__init__()
        self.allocated=0
        self.trims=0
    def memory_allocated(self):
        return self.allocated*2**30
    def empty_cache(self):
        self.trims+=1
        self.free+=self.reserved-self.allocated
        self.reserved=self.allocated

class Studio1023(unittest.TestCase):
    def test_pressure_trims_unused_blocks_only(self):
        c=TrimCuda();f=Factory()
        e=LocalEngine(EngineConfig(),SimpleNamespace(cuda=c,Generator=FakeGenerator),f)
        e.render("original adult fantasy sprite",steps=2,seed=1)
        self.assertFalse(e.last_run["vram"]["idle_cache_trimmed"])
        initial_trims=c.trims
        c.free=1;c.reserved=10;c.allocated=8
        e.render("original adult fantasy sprite",steps=2,seed=1,size=(640,960))
        self.assertEqual(c.trims,initial_trims+1)
        self.assertTrue(e.last_run["vram"]["idle_cache_trimmed"])
        self.assertEqual(len(f.builds),1)
        self.assertEqual(e.last_run["size"],(640,960))
        c.free=1;c.reserved=8.2;c.allocated=8
        e.render("original adult fantasy sprite",steps=2,seed=1)
        self.assertEqual(c.trims,initial_trims+1)
        self.assertFalse(e.last_run["vram"]["idle_cache_trimmed"])
    def test_new_guard_bg_and_costume(self):
        p=SimpleNamespace(tokenizer=Tok(),tokenizer_2=Tok())
        for key,wardrobe in (("guard","silver shoulder plates"),("elf_blonde","rust embroidered waistcoat"),("rabbitfolk","orange neck scarf")):
            args=bounded_prompts(p,profile_prompt(key,"front","neutral"),True,True,view="front",pose="neutral",profile_id=key,draft=True)
            self.assertIn(wardrobe,args["prompt_2"])
            self.assertIn("layered cel shadows",args["prompt_2"])
        g=make_draft((640,960),profile_id="guard")
        self.assertEqual(g.getpixel((0,0)),(204,216,226))
    def test_exact_original_candidate_ledger(self):
        root=Path(__file__).parent
        report=json.loads((root/"lora_staging/review_run_51360358637.json").read_text())
        ledger=json.loads((root/"lora_rejected_samples.json").read_text())
        self.assertEqual(report["expected"],9)
        self.assertEqual(report["rendered"],9)
        self.assertEqual(report["technical_pass"],7)
        self.assertTrue(report["complete"])
        self.assertEqual(report["art_approved"],0)
        self.assertCountEqual([r["profile_id"] for r in report["reviewed"]]+report["missing_profiles"],profile_ids())
        all_hashes={r["sha256"] for r in ledger["samples"]}
        for row in report["reviewed"]:
            self.assertFalse(row["art_approved"])
            self.assertEqual({i["kind"] for i in row["images"]},{"raw","matte","layout"} if row["prior_quality_gate"]["status"]=="needs_review" else {"raw","matte"})
            self.assertTrue(all(i["sha256"] in all_hashes for i in row["images"]))

if __name__=="__main__":unittest.main()
