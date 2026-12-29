import tempfile, unittest
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from art_region import cape_mask, local_target,target_color,audit_single_figure
from art_studio import render_local_art
from art_options import ArtOptions
from studio_assets import digest

def fixture():
    # Single distinct full-body silhouette with two shoulder-color panels.
    im=Image.new("RGB",(240,400),"#747474");d=ImageDraw.Draw(im)
    d.ellipse((95,15,145,80),fill="#eabd86",outline="#202020",width=2)
    d.rectangle((110,75,130,95),fill="#eabd86")
    d.polygon([(90,80),(55,108),(50,145),(103,126),(114,93)],fill="#264baf",outline="#202020",width=2)
    d.polygon([(130,80),(180,106),(190,140),(139,126),(126,93)],fill="#dca33b",outline="#202020",width=2)
    d.rectangle((100,95,139,125),fill="#e8e5dc")
    d.polygon([(92,126),(149,126),(174,348),(66,348)],fill="#e8e5dc",outline="#202020",width=2)
    d.rectangle((83,347,105,383),fill="#362c22");d.rectangle((137,347,159,383),fill="#362c22")
    return im

class RegionTests(unittest.TestCase):
    def test_target_parser(self):
        self.assertEqual(local_target("Change the short cape to forest green, preserve uniform"),"cape")
        self.assertEqual(target_color("Change the short cape to forest green, preserve uniform"),"#386746")
        self.assertEqual(target_color("Перефарбуй плащ у зелений"),"#467b4e")
        self.assertEqual(local_target("change hair and cape"),None)
        self.assertIsNone(target_color("Improve the cape embroidery"))
    def test_two_panels_and_protected_pixels(self):
        im=fixture()
        mask,audit=cape_mask(im)
        self.assertEqual(len(audit['panels']),2)
        self.assertEqual(mask.getpixel((119,45)),0);self.assertEqual(mask.getpixel((120,290)),0)
        self.assertEqual(mask.getpixel((0,0)),0)
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'ref.png';im.save(p)
            folder,report=render_local_art(None,"forest green cape",p,Path(t)/'out',mask=mask,
                                          color="#386746",selection_audit=audit)
            self.assertEqual(report['outside_mask_changed_pixels'],0)
            self.assertEqual(report['selection']['method'],'cape_shoulders_color_components_v1')
            self.assertTrue(report['alpha_unchanged'])
            self.assertGreater(report['changed_pixels'],50)
    def test_multiple_shapes_are_refused(self):
        im=fixture()
        canvas=Image.new('RGB',(480,400),'#747474');canvas.paste(im,(0,0));canvas.paste(im,(240,0))
        self.assertEqual(audit_single_figure(canvas)['status'],'review_required')
        with self.assertRaises(ValueError):cape_mask(canvas)
    def test_no_imaginary_mask_for_blank_image(self):
        with self.assertRaises(ValueError):cape_mask(Image.new('RGB',(240,400),'white'))

class CompositionTests(unittest.TestCase):
    def test_solo_prompt_and_reject_duplicates_before_detail(self):
        class Engine:
            last_run={'seed':7}
            def diagnostics(self):return {'free_gib':8}
            def render(self,prompt,status,**kw):
                self.prompt=prompt;self.kw=kw
                im=fixture();canvas=Image.new('RGB',(480,400),'#747474')
                canvas.paste(im,(0,0));canvas.paste(im,(240,0));return canvas
        with tempfile.TemporaryDirectory() as t:
            engine=Engine()
            _,r=__import__('art_studio').render_art(engine,'adult woman, full body, blue uniform',None,'image',Path(t),options=ArtOptions((480,400),'png','detail',7,model='anime'))
            self.assertTrue(engine.prompt.startswith('solo, one adult character'))
            self.assertIn('duplicate character',engine.kw['negative_detail'])
            self.assertEqual(r['composition_audit']['status'],'review_required')
            self.assertEqual(r['refinement']['status'],'skipped_composition_review')

class QualityGuardTests(unittest.TestCase):
    def test_neon_rejection_and_guide_fallback(self):
        from regional_quality import inspect_region,palette_guide
        im=Image.new('RGBA',(100,120),'#a78040')
        mask=Image.new('L',im.size);ImageDraw.Draw(mask).rectangle((20,20,60,80),fill=255)
        guide=palette_guide(im,mask,'#386746')
        bad=Image.new('RGBA',im.size,'#ffff00')
        audit=inspect_region(guide,bad,mask,'#386746')
        self.assertIn('target_color_not_preserved',audit['issues'])
        self.assertIn('new_neon_saturation',audit['issues'])
        self.assertEqual(inspect_region(guide,guide,mask,'#386746')['status'],'candidate')
        class Engine:
            last_run={'mode':'mask','model':'stub'}
            def render(self,prompt,status,**kwargs):
                self.kw=kwargs
                return Image.new('RGBA',kwargs['reference'].size,'#ffff00')
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'ref.png';im.save(p);engine=Engine()
            folder,r=render_local_art(engine,'green velvet',p,Path(t)/'out',mask=mask,guide_color='#386746')
            self.assertEqual(r['selected_mode'],'palette_fallback')
            self.assertEqual(r['quality_audit']['status'],'rejected')
            self.assertTrue((folder/'rejected_sdxl.png').is_file())
            self.assertEqual(Image.open(folder/'image.png').tobytes(),guide.tobytes())
            self.assertEqual(r['outside_mask_changed_pixels'],0)
            self.assertEqual(engine.kw['strength'],.38)
            self.assertEqual(max(engine.kw['size']),768)
            self.assertIn('neon colors',engine.kw['negative_detail'])
            folder,r=render_local_art(engine,'new fabric',p,Path(t)/'out',mask=mask)
            self.assertEqual(r['selected_mode'],'original_retained')
            self.assertEqual(r['changed_pixels'],0)
            self.assertEqual(Image.open(folder/'image.png').tobytes(),im.tobytes())
    def test_hair_seed_and_face_protect(self):
        from art_region import hair_mask
        im=fixture(); d=ImageDraw.Draw(im)
        d.polygon([(96,39),(98,22),(116,15),(140,22),(145,39),(128,31),(111,37)],fill='#d75915')
        mask,audit=hair_mask(im)
        self.assertEqual(audit['method'],'seeded_hair_color_v1')
        self.assertGreater(mask.getpixel((118,25)),0)
        self.assertEqual(mask.getpixel((119,50)),0)
        self.assertEqual(mask.getpixel((55,110)),0)
        with self.assertRaises(ValueError):hair_mask(fixture())
    def test_margin_guard(self):
        im=fixture()
        d=ImageDraw.Draw(im);d.rectangle((0,110,60,120),fill='#264baf')
        a=audit_single_figure(im)
        self.assertEqual(a['status'],'review_required')
        self.assertEqual(a.get('reason'),'foreground_touches_safe_margin')

class SemanticV2Tests(unittest.TestCase):
    def test_multiview_consensus_and_foreground(self):
        from art_region import clipseg_mask
        im=fixture()
        calls=[]
        def predict(frame,queries):
            calls.append((frame.size,queries))
            # Return simulated probabilities ONLY to unit-test coordinate
            # mapping, not to claim actual pretrained CLIPSeg performance.
            result=np.full((4,frame.height,frame.width),.05,np.float32)
            if len(calls)==1:
                result[:3,30:57,105:132]=.78
                result[:3,:8,:8]=.95 # background constrained away
                result[0,160:220,80:130]=.95 # single-query false positive
                result[:3,36:48,132:142]=.54 # weak attached pixels
            return result
        mask,audit=clipseg_mask(im,'hair','test-model',predict=predict)
        self.assertEqual(len(calls),2)
        self.assertEqual(audit['method'],'clipseg_multiview_v2')
        self.assertEqual(mask.size,im.size)
        self.assertEqual(mask.getpixel((2,2)),0)
        self.assertEqual(mask.getpixel((110,175)),0)
        self.assertGreater(mask.getpixel((112,40)),0)
        self.assertGreater(mask.getpixel((137,40)),0)
        self.assertTrue(audit['review_required'])
    def test_disjoint_masks_are_never_unioned(self):
        from art_region import reconcile_masks
        a=Image.new('L',(100,100));b=a.copy()
        ImageDraw.Draw(a).rectangle((20,20,55,55),fill=255)
        ImageDraw.Draw(b).rectangle((30,30,38,38),fill=255)
        out,report=reconcile_masks((a,{'method':'local'}),(b,{'method':'clipseg'}))
        self.assertEqual(report['semantic_status'],'partial')
        self.assertEqual(out.tobytes(),a.tobytes())
        other=Image.new('L',a.size);ImageDraw.Draw(other).rectangle((65,65,85,85),fill=255)
        with self.assertRaises(ValueError):reconcile_masks((a,{}),(other,{}))
    def test_unavailable_model_is_audited_fallback(self):
        from art_region import propose_mask
        from unittest.mock import patch
        with patch('art_region.clipseg_mask',side_effect=ValueError('uncertain')):
            out,report=propose_mask(fixture(),'cape','test-model')
            self.assertEqual(report['semantic_status'],'unavailable_or_refused')
            self.assertEqual(report['semantic_error'],'uncertain')
            self.assertEqual(out.tobytes(),cape_mask(fixture())[0].tobytes())
            with self.assertRaises(ValueError):propose_mask(fixture(),'sleeve','test-model')
    def test_empty_or_nonfinite_semantic_scores_refused(self):
        from art_region import clipseg_mask
        for value in (.08,np.nan):
            with self.assertRaises(ValueError):
                clipseg_mask(fixture(),'cape','test-model',predict=lambda frame,q:np.full((4,16,16),value,np.float32))

class DetailV5Tests(unittest.TestCase):
    def test_texture_loss_detected_not_confused_with_seams(self):
        from regional_quality import inspect_detail
        im=Image.new('RGB',(100,100),'#808080')
        d=ImageDraw.Draw(im)
        for x in range(10,90,5):d.line((x,10,x,90),fill='#707070',width=1)
        mask=Image.new('L',im.size);ImageDraw.Draw(mask).rectangle((10,10,89,89),fill=255)
        flat=Image.new('RGB',im.size,'#808080')
        self.assertIn('lost_fine_detail',inspect_detail(im,flat,mask)['issues'])
        self.assertIn('insufficient_detail_change',inspect_detail(im,im,mask)['issues'])
        # Stronger but controlled seams inside the mask count as a change.
        better=im.copy();d=ImageDraw.Draw(better)
        for y in range(15,85,6):d.line((12,y,87,y),fill='#707070',width=1)
        self.assertEqual(inspect_detail(im,better,mask)['status'],'candidate')
    def test_material_profile_and_fallback(self):
        from regional_quality import palette_guide
        im=fixture().convert('RGBA');mask,_=cape_mask(im)
        class Engine:
            last_run={'mode':'mask','model':'test'}
            def render(self,prompt,status,**kwargs):
                self.kw=kwargs
                return kwargs['reference'].copy()
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'ref.png';im.save(p);engine=Engine()
            folder,r=render_local_art(engine,'detailed woven cape',p,Path(t)/'out',mask=mask,guide_color='#386746')
            self.assertEqual(r['selected_mode'],'palette_fallback')
            self.assertIn('insufficient_detail_change',r['detail_audit']['issues'])
            self.assertEqual(engine.kw['strength'],.46)
            self.assertEqual(engine.kw['steps'],32)
            self.assertEqual(Image.open(folder/'image.png').tobytes(),palette_guide(im,mask,'#386746').tobytes())
            self.assertEqual(r['outside_mask_changed_pixels'],0)
    def test_identity_reference_propagated_to_second_pass(self):
        from art_studio import render_art
        class Engine:
            last_run={'seed':22}
            def diagnostics(self):return {'free_gib':8}
            def render(self,prompt,status,**kw):
                self.calls.append(kw);return Image.new('RGB',kw['size'],'#987654')
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'identity.png';fixture().save(p);e=Engine();e.calls=[]
            _,report=render_art(e,'A fantasy landscape',None,'image',Path(t)/'out',identity=p,
                                 options=ArtOptions((256,256),'png','detail',22))
            self.assertEqual(report['refinement']['status'],'complete')
            self.assertEqual([c['identity'] for c in e.calls],[p,p])
    def test_plain_background_texture_warning(self):
        from unittest.mock import patch
        # Mock the already separately tested foreground extraction so the
        # background metric is isolated from matte classification.
        im=fixture();arr=np.array(im)
        fg=np.zeros(arr.shape[:2],bool);fg[15:383,50:191]=True
        patterned=(np.indices(fg.shape).sum(axis=0)%2)*24+102
        arr[~fg]=np.repeat(patterned[...,None],3,axis=2)[~fg]
        with patch('art_region.foreground',return_value=(fg,(50,15,191,384))):
            a=audit_single_figure(Image.fromarray(arr))
        self.assertEqual(a['reason'],'nonplain_background_texture')
        self.assertGreater(a['background_audit']['texture_fraction'],.08)

class FaceRegionV6Tests(unittest.TestCase):
    def test_face_region_encloses_ink_excludes_hair_and_costume(self):
        from art_region import face_mask
        im=fixture();d=ImageDraw.Draw(im)
        d.polygon([(96,39),(98,22),(116,15),(140,22),(145,39),(128,31),(111,37)],fill='#d75915')
        d.line((104,70,137,70),fill='#202020',width=3)
        d.ellipse((109,42,114,47),fill='#252025');d.ellipse((126,42,131,47),fill='#252025')
        mask,audit=face_mask(im)
        self.assertGreater(mask.getpixel((111,44)),0)
        self.assertEqual(mask.getpixel((118,24)),0)
        self.assertEqual(mask.getpixel((120,110)),0)
        self.assertEqual(audit['target'],'face')
        with self.assertRaises(ValueError):face_mask(Image.new('RGB',im.size,'white'))

    def test_face_ink_guard_and_profile(self):
        from regional_quality import inspect_face_structure
        im=Image.new("RGBA",(128,128),"#edc69e");d=ImageDraw.Draw(im)
        d.ellipse((43,43,53,55),fill='#292026');d.ellipse((75,43,85,55),fill='#292026');d.line((58,77,71,77),fill='#292026',width=3)
        m=Image.new('L',im.size);ImageDraw.Draw(m).rectangle((24,24,105,105),fill=255)
        self.assertEqual(inspect_face_structure(im,im,m)['status'],'candidate')
        self.assertEqual(inspect_face_structure(im,Image.new('RGBA',im.size,'#edc69e'),m)['status'],'rejected')
        class Engine:
            last_run={'mode':'mask'}
            def render(self,prompt,status,**kw):
                self.prompt=prompt;self.kw=kw
                return Image.new('RGBA',kw['reference'].size,'#edc69e')
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'ref.png';im.save(p);e=Engine()
            _,r=render_local_art(e,'refine face detail',p,Path(t)/'out',mask=m,selection_audit={'target':'face'})
            self.assertEqual(r['selected_mode'],'original_retained')
            self.assertEqual(r['regional_profile'],'face_detail_v3')
            self.assertEqual(e.kw['strength'],.40)
            self.assertNotIn('fabric weave',e.prompt)
            self.assertTrue(r['alpha_unchanged'])
            self.assertEqual(r['changed_pixels'],0)

    def test_face_multiview_coordinate_and_no_torso(self):
        from art_region import clipseg_mask
        im=fixture();calls=[]
        def predict(frame,queries):
            calls.append(frame.size)
            result=np.full((4,frame.height,frame.width),.05,np.float32)
            if len(calls)==1:
                result[:3,35:55,108:132]=.85
                result[:3,180:220,100:140]=.99
            return result
        mask,a=clipseg_mask(im,'face','test',predict=predict)
        self.assertEqual(len(calls),3)
        self.assertGreater(mask.getpixel((120,45)),0)
        self.assertEqual(mask.getpixel((120,200)),0)
        self.assertEqual(local_target('Improve the face, preserve hair'),'face')

    def test_sleeve_crops_bound_head_and_lower_body(self):
        from art_region import clipseg_mask
        im=fixture();calls=[]
        def predict(frame,queries):
            calls.append(frame.size)
            result=np.full((4,frame.height,frame.width),.05,np.float32)
            if len(calls)==1:
                result[:3,103:125,60:85]=.9
                result[:3,27:55,110:132]=.95
                result[:3,320:345,100:140]=.99
            return result
        mask,a=clipseg_mask(im,'sleeve','test',predict=predict)
        self.assertEqual(len(calls),4)
        self.assertGreater(mask.getpixel((70,111)),0)
        self.assertEqual(mask.getpixel((120,40)),0)
        self.assertEqual(mask.getpixel((120,330)),0)

    def test_natural_target_face_and_eye_color_requires_selection(self):
        from natural_art import route_message
        action,req=route_message("Деталізуй обличчя",False,"image")
        self.assertEqual(action,"natural_art")
        self.assertEqual(req[0].intent,"auto_local_edit")
        self.assertEqual(req[0].target,"face")
        action,req=route_message("Зміни колір очей на синій",False,"image")
        self.assertEqual(req[0].intent,"local_choice")

class ArtV7Tests(unittest.TestCase):
    def test_relative_segmentation_requires_real_local_evidence(self):
        from art_region import anchor_support
        fg=np.ones((80,80),bool)
        mask=Image.new('L',(80,80));ImageDraw.Draw(mask).rectangle((25,25,50,50),fill=255)
        a=np.asarray(mask)>0
        score=np.full((80,80),.12,np.float32);margin=np.full_like(score,.02)
        score[a]=.36;margin[a]=.16
        evidence,_,report=anchor_support(score,margin,fg,mask)
        self.assertTrue(np.array_equal(evidence,a));self.assertTrue(report['not_independent_mask'])
        with self.assertRaises(ValueError):anchor_support(np.full_like(score,.36),np.full_like(score,.16),fg,mask)
        with self.assertRaises(ValueError):anchor_support(score,np.zeros_like(score),fg,mask)

    def test_regional_canvas_memory_budget(self):
        from art_studio import regional_canvas
        from types import SimpleNamespace
        class Engine:
            config=SimpleNamespace(family='sdxl')
            def __init__(self,free):self.free=free
            def diagnostics(self):return {'device':'cuda','free_gib':self.free}
        small=regional_canvas(Engine(1.5),(300,240),face=True,detailed=True)
        large=regional_canvas(Engine(8),(300,240),face=True,detailed=True)
        self.assertLessEqual(small[0]*small[1],400_000)
        self.assertGreater(large[0]*large[1],small[0]*small[1])
        self.assertTrue(all(x%64==0 for x in large))

    def test_face_halves_report_eye_removal(self):
        from regional_quality import inspect_face_structure
        im=Image.new("RGBA",(140,110),"#edc69e");d=ImageDraw.Draw(im)
        d.ellipse((30,36,45,52),fill='#292026');d.ellipse((88,36,103,52),fill='#292026')
        mask=Image.new('L',im.size);ImageDraw.Draw(mask).rectangle((12,12,125,95),fill=255)
        bad=im.copy();ImageDraw.Draw(bad).rectangle((25,30,50,57),fill='#edc69e')
        audit=inspect_face_structure(im,bad,mask)
        self.assertIn('facial_ink_left',audit['issues'])
        self.assertEqual(audit['status'],'rejected')

    def test_art_prompt_shares_identity_and_pose_between_clip_encoders(self):
        from local_engine import bounded_prompts
        from test_studio_1010 import Tok
        from types import SimpleNamespace
        pipe=SimpleNamespace(tokenizer=Tok(),tokenizer_2=Tok())
        prompt='solo, one adult character, full body, feet visible, centered, clean lineart, cel shading, adult fantasy guard, auburn braids, blue armor, brown boots, gray background, expressive eyes, detailed steel seams'
        r=bounded_prompts(pipe,prompt,False)
        self.assertIn('auburn braids',r['prompt'])
        self.assertIn('blue armor',r['prompt_2'])
        self.assertIn('brown boots',r['prompt_2'])
        self.assertIn('malformed hands',r['negative_prompt'])
        self.assertEqual(r['prompt'],r['prompt_2'])

class ArtV8Tests(unittest.TestCase):
    def test_shared_clip_budget_keeps_identity_wardrobe_and_explicit_mask(self):
        from local_engine import bounded_prompts
        from types import SimpleNamespace
        import re
        # A punctuation-sensitive stand-in; CI also records real CLIP tokens.
        class Tok:
            model_max_length=77
            def num_special_tokens_to_add(self,pair=False):return 2
            def encode(self,t,add_special_tokens=False):return re.findall(r"[\w]+|[^\w\s]",t)
            def decode(self,ids,skip_special_tokens=True):return " ".join(ids)
        pipe=SimpleNamespace(tokenizer=Tok(),tokenizer_2=Tok())
        p="solo, one adult character, full body, feet visible, centered, clean lineart, cel shading, 1girl, adult woman, simple background, flat uniform backdrop, blank margins, plain light gray background, an original adult fantasy guard woman, standing three-quarter view, auburn braids, expressive brown eyes, navy short shoulder cape, ochre fitted tunic with leather seam lines, brown trousers, leather boots, anatomically coherent hands, detailed iris highlights, natural adult proportions, thin expressive ink lines, crisp two-tone cel shading, expressive eyes, detailed face, best quality"
        r=bounded_prompts(pipe,p,False)
        self.assertEqual(r["prompt"],r["prompt_2"])
        for word in ("adult woman","auburn braids","brown eyes","full body","ochre fitted tunic","brown trousers","leather boots","cel shading"):
            self.assertIn(word,r["prompt"])
        self.assertIn("face mask",r["negative_prompt"])
        self.assertLessEqual(len(pipe.tokenizer.encode(r["prompt"])),75)
        masked=bounded_prompts(pipe,p+", wearing a helmet",False)
        self.assertNotIn("helmet",masked["negative_prompt"])

    def test_zero_vram_and_small_total_are_bounded(self):
        from art_studio import regional_canvas
        from types import SimpleNamespace
        class Engine:
            config=SimpleNamespace(family='sdxl')
            def __init__(self,free,total):self.free,self.total=free,total
            def diagnostics(self):return {'device':'cuda','free_gib':self.free,'total_gib':self.total}
        for free,total in [(0,8),(3,4)]:
            w,h=regional_canvas(Engine(free,total),(300,240),face=True,detailed=True)
            self.assertLessEqual(w*h,260_000)

    def test_bounded_crop_verifies_only_local_mask(self):
        from art_region import corroborate_anchor_crop
        im=fixture();mask=Image.new("L",im.size)
        ImageDraw.Draw(mask).rectangle((108,40,132,59),fill=255)
        local=(mask,{"method":"local","target":"face"})
        box=(96,28,145,72) # computed 12px pad, right/bottom exclusive
        def predict(frame,queries):
            raw=np.full((4,frame.height,frame.width),.08,np.float32)
            raw[:3,12:32,12:37]=.78
            return raw
        returned,a=corroborate_anchor_crop(im,"face",local,"fake",predict)
        self.assertEqual(returned.tobytes(),mask.tobytes())
        self.assertEqual(a["semantic_status"],"relative_anchor_crop_only")
        with self.assertRaises(ValueError):
            corroborate_anchor_crop(im,"face",local,"fake",lambda frame,q:np.full((4,frame.height,frame.width),.65,np.float32))

class ArtV9Tests(unittest.TestCase):
    def test_approved_deep_face_and_iris_selection(self):
        from costume_detail_lab import source
        from art_region import face_mask
        mask,audit=face_mask(source())
        self.assertEqual(audit['method'],'bounded_face_palette_v4_deep')
        self.assertGreaterEqual(audit['contrasting_iris_pixels'],100)
        self.assertGreater(mask.getpixel((536,276)),100)
        self.assertGreater(mask.getpixel((589,283)),200)
        for p in ((553,220),(560,354),(555,371),(560,253)):
            self.assertEqual(mask.getpixel(p),0)
    def test_explicit_alpha_cleanup_on_immutable_original(self):
        from costume_detail_lab import source,ROOT,CONTROL_HASH
        from art_studio import remove_art_background
        import json
        im=source();ref=ROOT/'reference_assets/approved.png'
        original=np.asarray(im)
        with tempfile.TemporaryDirectory() as d:
            path=remove_art_background(ref,Path(d))
            arr=np.asarray(Image.open(path).convert('RGBA'))
            np.testing.assert_array_equal(arr[:,:,:3],original[:,:,:3])
            alpha=original[:,:,3]
            np.testing.assert_array_equal(arr[:,:,3],np.where(alpha<=2,0,alpha))
            self.assertEqual(digest(ref),CONTROL_HASH)
            r=json.loads((path.parent/'report.json').read_text())
            self.assertEqual(r['alpha_cleanup']['pixels_removed'],13385)
    def test_minimal_windows_dependencies(self):
        import sys,importlib.util
        from unittest.mock import patch
        from costume_detail_lab import source
        from art_region import face_mask
        from matte_fringe import clear_negligible_alpha
        im=source()
        with patch.dict(sys.modules,{"scipy":None,"scipy.ndimage":None}):
            _,cleanup=clear_negligible_alpha(im)
            self.assertEqual(cleanup["pixels_removed"],13385)
            if importlib.util.find_spec("cv2") is None:
                self.skipTest("OpenCV-only face path is verified in Windows CI")
            mask,audit=face_mask(im)
            self.assertEqual(audit["method"],"bounded_face_palette_v4_deep")
            self.assertGreater(mask.getpixel((589,283)),200)
    def test_armor_target_restricted_view(self):
        from art_region import _semantic_views
        self.assertEqual(local_target('Refine the armor, preserve the face'),'armor')
        fg,views=_semantic_views(fixture().convert('RGBA'),'armor')
        self.assertGreater(len(views),1)
        self.assertFalse(fg[:65].any())
        self.assertFalse(fg[220:].any())
    def test_pose_and_trouser_constraints_are_conditional(self):
        from local_engine import natural_figure_conditioning
        prompt='original adult fantasy guard woman, full body, standing three-quarter view, arms relaxed at sides, auburn braids, brown eyes, slim brown trousers, leather boots, short navy cape, ochre fitted tunic, clean lineart, cel shading, plain light gray background'
        r=natural_figure_conditioning(None,None,prompt)
        for term in ('arms relaxed at sides','slim brown trousers','short navy cape','cel shading','blank margins'):
            self.assertIn(term,r['prompt'])
        for term in ('outstretched arms','baggy pants','floor shadow'):
            self.assertIn(term,r['negative_prompt'])
        r=natural_figure_conditioning(None,None,'adult woman, arms raised, baggy pants, forest background')
        for term in ('outstretched arms','baggy pants','floor shadow'):
            self.assertNotIn(term,r['negative_prompt'])
