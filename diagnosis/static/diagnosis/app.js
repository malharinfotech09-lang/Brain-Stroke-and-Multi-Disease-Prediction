document.addEventListener("DOMContentLoaded", () => {
  const scan = document.querySelector("#id_scan");
  const sample = document.querySelector("#id_sample");
  const note = document.querySelector("#id_note");
  const textSample = document.querySelector("#id_text_sample");
  const noteFile = document.querySelector("#id_note_file");
  scan?.addEventListener("change", () => { if (scan.files.length) sample.value = ""; });
  sample?.addEventListener("change", () => { if (sample.value) scan.value = ""; });
  note?.addEventListener("input", () => { if (note.value.trim()) { textSample.value = ""; noteFile.value = ""; } });
  textSample?.addEventListener("change", () => { if (textSample.value) { note.value = ""; noteFile.value = ""; } });
  noteFile?.addEventListener("change", () => { if (noteFile.files.length) { note.value = ""; textSample.value = ""; } });
});
