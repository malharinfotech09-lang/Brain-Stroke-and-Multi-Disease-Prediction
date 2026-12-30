from io import BytesIO
from pathlib import Path
import numpy as np
from PIL import Image
from django.test import SimpleTestCase, TestCase
from django.contrib.auth.models import User
from django.core.files.uploadedfile import SimpleUploadedFile
from django.urls import reverse
from ml.image_processing import decode_image, preprocess, model_input, threshold_overlay, image_uri
from ml.training import group_split
from ml.predict import predict_image, predict_image_explain, predict_text, predict_text_explain

ROOT = Path(__file__).resolve().parents[1]

class ImageTests(SimpleTestCase):
    def test_threshold_and_shapes(self):
        buf = BytesIO()
        rgb = np.zeros((64, 64, 3), dtype=np.uint8); rgb[:, 32:] = 255
        Image.fromarray(rgb).save(buf, "PNG")
        original, gray, denoised, binary = preprocess(decode_image(buf.getvalue()))
        self.assertEqual(original.shape, (256,256,3))
        self.assertEqual(gray.shape, (256,256))
        self.assertEqual(set(np.unique(binary)), {0,255})
        self.assertEqual(binary[128, 32], 0)
        self.assertEqual(binary[128, 224], 255)
        self.assertEqual(model_input(rgb).shape, (64,64,1))
        self.assertTrue(0 <= model_input(rgb).min() <= model_input(rgb).max() <= 1)
        self.assertNotEqual(threshold_overlay(original,binary)[128,224].tolist(), original[128,224].tolist())
        self.assertTrue(image_uri(gray).startswith("data:image/png;base64,"))

    def test_invalid_image(self):
        with self.assertRaises(ValueError):
            decode_image(b"not a picture")

    def test_bad_threshold(self):
        with self.assertRaises(ValueError):
            preprocess(np.zeros((4,4,3),dtype=np.uint8), 256)

    def test_group_split(self):
        labels = ["a","a","b","b"]*10
        groups = [i//2 for i in range(40)]
        train,test = group_split(labels, groups)
        self.assertFalse(set(np.array(groups)[train]) & set(np.array(groups)[test]))
        self.assertEqual(set(np.array(labels)[test]), {"a","b"})

class ModelTests(SimpleTestCase):
    def test_stroke_model_and_cam(self):
        rgb = decode_image((ROOT/"dataset/images/hemorrhagic_stroke/000.png").read_bytes())
        scores, heat, source = predict_image(rgb)
        self.assertEqual(len(scores), 3)
        self.assertAlmostEqual(sum(s["score"] for s in scores), 100, delta=.1)
        self.assertEqual(source, "synthetic_demo")
        self.assertTrue(np.isfinite(heat).all())
        self.assertTrue(0 <= heat.min() <= heat.max() <= 1)

    def test_xai_group_and_occlusion(self):
        rgb = decode_image((ROOT/"dataset/images/hemorrhagic_stroke/000.png").read_bytes())
        scores, heat, source, e = predict_image_explain(rgb)
        self.assertAlmostEqual(e["stroke"]+e["normal"], 1, delta=1e-5)
        self.assertTrue(e["is_stroke"])
        self.assertFalse(e["uncertain"])
        self.assertTrue(0 <= e["region"]["after"] <= 1)
        self.assertGreater(e["region"]["drop"], .1)
        self.assertAlmostEqual(e["region"]["drop"], e["target"]-e["region"]["after"], delta=1e-6)
        self.assertEqual(e["region"]["size"], 16)

    def test_normal_example_flags_uncertainty(self):
        rgb = decode_image((ROOT/"dataset/images/normal_brain/000.png").read_bytes())
        _, _, _, e = predict_image_explain(rgb)
        self.assertFalse(e["is_stroke"])
        self.assertTrue(e["uncertain"])

    def test_text_model(self):
        scores, source = predict_text("Fictional record: episodes of wheezing; chest tightness; nighttime cough.")
        self.assertEqual(len(scores), 5)
        self.assertAlmostEqual(sum(s["score"] for s in scores),100,delta=.1)
        self.assertEqual(source,"synthetic_demo")

    def test_text_explanation(self):
        scores, source, e = predict_text_explain("Fictional record: increased thirst; frequent urination; increased hunger.")
        self.assertEqual(e["target"], scores[0]["name"])
        self.assertGreater(e["tested"], 0)
        for item in e["important"]:
            self.assertGreaterEqual(item["drop"], .005)
            self.assertAlmostEqual(item["before"]-item["after"], item["drop"])

    def test_unknown_vocabulary(self):
        with self.assertRaises(ValueError):
            predict_text("zxqprmv")

class WebsiteTests(TestCase):
    def test_auth_and_register(self):
        self.assertEqual(self.client.get(reverse("dashboard")).status_code, 302)
        response = self.client.post(reverse("register"), {"username":"researcher", "password1":"Lab!demo6347#", "password2":"Lab!demo6347#"})
        self.assertRedirects(response, reverse("dashboard"))
        self.assertTrue(User.objects.get(username="researcher").check_password("Lab!demo6347#"))
        self.assertEqual(self.client.post(reverse("logout")).status_code, 302)

    def setUp(self):
        self.user = User.objects.create_user(username="test", password="safe-password-123!")

    def test_combined_demo(self):
        self.client.force_login(self.user)
        response = self.client.post(reverse("dashboard"), {"sample":"hemorrhagic_stroke","threshold":127,"text_sample":"asthma"})
        self.assertEqual(response.status_code, 200)
        for title in ("Original image","Grayscale","Binary image","Affected-region visualization","Grad-CAM attribution","Why did the model predict this?","Occlusion sensitivity test","Random Forest demo result"):
            self.assertContains(response, title)
        self.assertIsNotNone(response.context["image_result"]["scores"])
        self.assertIsNotNone(response.context["image_result"]["xai"])
        self.assertEqual(len(response.context["text_result"]["scores"]), 5)

    def test_separate_modules(self):
        self.client.force_login(self.user)
        response=self.client.get(reverse("dashboard"), {"module":"multi"})
        self.assertEqual(response.context["active_module"], "multi")
        self.assertContains(response,"Multi-Disease")
        response=self.client.post(reverse("dashboard"), {"module":"multi","threshold":127,"text_sample":"diabetes"})
        self.assertContains(response,"Why this disease prediction?")
        self.assertTrue(response.context["text_result"]["xai"]["features"])
        self.assertNotIn("image_result",response.context)
        response=self.client.post(reverse("dashboard"), {"module":"brain","threshold":127,"sample":"normal_brain"})
        self.assertContains(response,"Brain stroke pattern?")
        self.assertTrue(response.context["image_result"]["xai"]["uncertain"])
        self.assertEqual(response.context["image_result"]["xai"]["answer"],"NO")

    def test_upload_preprocessing_only(self):
        self.client.force_login(self.user)
        raw = (ROOT/"dataset/images/normal_brain/000.png").read_bytes()
        response = self.client.post(reverse("dashboard"), {"scan":SimpleUploadedFile("scan.png",raw,content_type="image/png"),"threshold":127})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.context["image_result"]["stages"]),4)
        self.assertIsNone(response.context["image_result"]["scores"])
        self.assertContains(response,"Threshold-selected pixels")

    def test_invalid_upload(self):
        self.client.force_login(self.user)
        response = self.client.post(reverse("dashboard"), {"scan":SimpleUploadedFile("fake.png",b"fake"),"threshold":127})
        self.assertContains(response, "not a readable PNG or JPEG")

    def test_note_upload(self):
        self.client.force_login(self.user)
        response = self.client.post(reverse("dashboard"), {"note_file":SimpleUploadedFile("note.txt", b"Fictional record: one-sided headache; throbbing head pain; sensitivity to bright light."),"threshold":127})
        self.assertContains(response,"Text classification results")

    def test_empty_submission(self):
        self.client.force_login(self.user)
        self.assertContains(self.client.post(reverse("dashboard"),{"threshold":127}),"Choose at least one")
