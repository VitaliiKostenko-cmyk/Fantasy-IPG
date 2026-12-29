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
