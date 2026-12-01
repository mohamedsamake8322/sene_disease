# Sènè Disease

## Run the Streamlit application

From this directory, run:

```powershell
streamlit run app.py
```

`app.py` is the single Streamlit entry point. It opens the main detection
interface in `ui/streamlit_page.py`.

The interface defaults to the hosted prediction API. To use another API, enter
its base URL in the sidebar, or set `API_URL` before starting Streamlit:

```powershell
$env:API_URL = "http://127.0.0.1:8000"
streamlit run app.py
```

The page sends the selected `mode` and `culture` along with the image. The F2
FastAPI endpoint in `hf_spaces_api/` accepts those fields and filters its
352-class predictions accordingly once that API version is deployed.

French and English interface strings are maintained in `utils/i18n.py`.
Optional BLIP2 explanations and database logging are used only when their
modules are available. Existing `prediction_logs/` output is preserved.

## Export the F2 model to Hugging Face

Attach the Kaggle dataset containing `f2_run1_ckpt_final.pt`,
`f2_run1_meta.json`, and `f2_run1_classes.json`. Add a Kaggle secret named
`HF_TOKEN` with write access to the target model repository, then run:

```bash
python export_model.py --input-dir /kaggle/input
```

This stages the checkpoint and its metadata under
`/kaggle/working/f2_run1_hf_upload` without uploading. To upload, add
`--upload`. Files are placed at the root of
`mohamedsamake8322/maladie-plantes-dinov2`; use `--repo-id` to select another
model repository. The upload replaces the old `dinov2_v7_infer.pt` and
`dinov2_v7_infer.classes.json` files and removes the previous `f2_run1/`
subfolder. Other files, including `model_def.py` and `idx_to_class.json`, are
preserved. The API implementation in `hf_spaces_api/` loads the verified F2
checkpoint format, initializes the DINOv2 backbone, and applies the checkpoint
weights. The Hugging Face Space must still be redeployed before its hosted API
serves F2.

## Project layout

- `app.py`: single Streamlit entry point.
- `ui/streamlit_page.py`: primary Sènè Disease interface.
- `ui/standalone_streamlit.py`: separate legacy standalone interface.
- `utils/i18n.py`: French/English UI translations.
- `export_model.py`: stages and optionally uploads the F2 Run 1 artifacts.
- `api/`: API implementation.
- `services/`: detection and vision services.
- `models/`: detection data models.
- `hf_spaces_api/`: Hugging Face Spaces API and deployment files.
- `hf_spaces_api/f2_model.py` and `hf_spaces_api/model_core.py`: F2 classifier
  and production inference loader.
- `inference_v3.py`, `ecran.py`, `questions.py`: local v3 inference and
  confirmation flow; model weights are configured separately.
