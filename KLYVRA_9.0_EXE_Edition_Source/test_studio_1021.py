"""Roster case isolation, original art conditioning and CUDA budget regression."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from character_profiles import profile_ids,profile_prompt
from cpu_preflight import select_case
from local_engine import LocalEngine,EngineConfig,bounded_prompts
from test_graphics_generation import FakeCuda,FakeGenerator,Factory
from test_studio_1010 import Tok

class PressureCuda(FakeCuda):
    def __init__(self):
        super().__init__(16)
        self.free=16
        self.reserved=0
    def mem_get_info(self):return self.free*2**30,24*2**30
    def memory_reserved(self):return self.reserved*2**30

class Studio1021(unittest.TestCase):
    def test_isolated_roster_cases(self):
        keys=[]
        for name in ("benchmark_sdxl_profile.json","benchmark_sdxl_roster_b.json","benchmark_sdxl_roster_c.json"):
            spec=json.loads(Path(__file__).with_name(name).read_text())
            before=json.dumps(spec)
            for case in spec["cases"]:
                key=case["options"]["profile_id"];keys.append(key)
                self.assertEqual(select_case(spec,key)["cases"],[case])
            with self.assertRaises(ValueError):select_case(spec,"missing")
            self.assertEqual(json.dumps(spec),before)
        self.assertCountEqual(keys,profile_ids())

    def test_animal_eared_human_characters_both_encoders(self):
        pipe=SimpleNamespace(tokenizer=Tok(),tokenizer_2=Tok())
        for key,ear in (("rabbitfolk","rabbit ears"),("catfolk","cat ears")):
            for view in ("front","back","threequarter"):
                args=bounded_prompts(pipe,profile_prompt(key,view,"neutral"),True,True,view=view,pose="neutral",profile_id=key,draft=True)
                for field in ("prompt","prompt_2"):
                    self.assertIn(ear,args[field])
                    self.assertIn("adult human",args[field])
                    self.assertEqual("human-faced" in args[field],view!="back")
                    self.assertIn("cel shading",args[field])
                for field in ("negative_prompt","negative_prompt_2"):
                    self.assertIn("animal head",args[field])
                    self.assertIn("muzzle",args[field])
    def test_warm_budget_under_external_pressure(self):
        cuda=PressureCuda(); f=Factory()
        e=LocalEngine(EngineConfig(),SimpleNamespace(cuda=cuda,Generator=FakeGenerator),f)
        e.render("original adult character sprite",steps=2,seed=1)
        first=f.calls[-1]["width"],f.calls[-1]["height"]
        cuda.free=2;cuda.reserved=4
        self.assertEqual(e._warm_cuda_budget(e.diagnostics(),16),6)
        e.render("original adult character sprite",steps=2,seed=1)
        second=f.calls[-1]["width"],f.calls[-1]["height"]
        self.assertLess(second[0]*second[1],first[0]*first[1])
        cuda.free=1
        e.render("original adult character sprite",steps=2,seed=1)
        third=f.calls[-1]["width"],f.calls[-1]["height"]
        self.assertLessEqual(third[0]*third[1],second[0]*second[1])
        e.render("original adult character sprite",steps=2,seed=1,size=(640,960))
        self.assertEqual((f.calls[-1]["width"],f.calls[-1]["height"]),(640,960))
        self.assertEqual(len(f.builds),1)
    def test_readiness_reports_missing_roster_not_approval(self):
        from lora_readiness import readiness
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as root:
            r=readiness([],root)
            self.assertFalse(r["full_roster_coverage"])
            self.assertEqual(r["roster_eligible_families"],0)
            self.assertCountEqual(r["roster_missing_profiles"],profile_ids())
            self.assertFalse(r["ready_for_training"])
    def test_review_ledgers_do_not_assert_approval(self):
        base=Path(__file__).parent/"lora_staging"
        for run,count in ((51113994077,8),(51117664384,4)):
            r=json.loads((base/f"review_run_{run}.json").read_text())
            self.assertEqual(r["rendered"],count)
            self.assertEqual(len(r["reviewed"]),count)
            self.assertIn("catfolk",r["missing_profiles"])
            self.assertFalse(r["complete"])
            self.assertEqual(r["art_approved"],0)
            for row in r["reviewed"]:
                self.assertFalse(row["art_approved"])
                self.assertIn("raw",{i["kind"] for i in row["images"]})

if __name__=="__main__":unittest.main()
