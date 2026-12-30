from django import forms
from ml.image_processing import MAX_BYTES

SAMPLES = [
    ("", "Select a synthetic example (optional)"),
    ("normal_brain", "Normal-brain phantom"),
    ("hemorrhagic_stroke", "Bright-region phantom (hemorrhagic class)"),
    ("ischemic_stroke", "Dark-region phantom (ischemic class)"),
]
TEXT_SAMPLES = [
    ("", "Select a fictional note (optional)"),
    ("diabetes", "Diabetes example"),
    ("hypertension", "Hypertension example"),
    ("asthma", "Asthma example"),
    ("migraine", "Migraine example"),
    ("anemia", "Anemia example"),
]

class AnalysisForm(forms.Form):
    scan = forms.FileField(required=False, widget=forms.ClearableFileInput(attrs={"accept": ".png,.jpg,.jpeg,image/png,image/jpeg"}))
    sample = forms.ChoiceField(choices=SAMPLES, required=False)
    threshold = forms.IntegerField(min_value=0, max_value=255, initial=127)
    demo_model = forms.BooleanField(required=False, initial=True)
    note = forms.CharField(required=False, max_length=3000, widget=forms.Textarea(attrs={"rows": 5, "placeholder": "Paste a fictional or de-identified practice record…"}))
    text_sample = forms.ChoiceField(choices=TEXT_SAMPLES, required=False)
    note_file = forms.FileField(required=False, widget=forms.ClearableFileInput(attrs={"accept": ".txt,text/plain"}))

    def clean_scan(self):
        value = self.cleaned_data.get("scan")
        if value and value.size > MAX_BYTES:
            raise forms.ValidationError("Image must be at most 8 MB.")
        return value

    def clean_note_file(self):
        value = self.cleaned_data.get("note_file")
        if value and value.size > 12000:
            raise forms.ValidationError("Text file must be at most 12 KB.")
        return value

    def clean(self):
        data = super().clean()
        if not any(data.get(key) for key in ("scan","sample","note","text_sample","note_file")):
            raise forms.ValidationError("Choose at least one example, upload an image, or enter a note.")
        if sum(bool(data.get(key)) for key in ("scan","sample")) > 1:
            self.add_error("sample","Choose either a scan upload or a synthetic sample.")
        if sum(bool(data.get(key)) for key in ("note","text_sample","note_file")) > 1:
            self.add_error("text_sample","Choose only one note source.")
        return data
