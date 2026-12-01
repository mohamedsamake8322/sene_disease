# Sènè Disease F2 API

FastAPI service that loads the F2 DINOv2-base classifier from the Hugging Face
model repository and provides plant disease and pest predictions.

## 🌟 Features

- ✅ **FastAPI** backend with automatic OpenAPI docs
- ✅ **F2 classifier** with 352 plant-disease and pest classes
- ✅ **Diagnostic filters** by disease, insect, and crop
- ✅ **Health checks** and monitoring
- ✅ **Docker deployment** ready

## � Déploiement sur HF Spaces

### Méthode Automatique (Recommandée)

1. **Définir votre token HF:**
   ```bash
   export HUGGINGFACE_TOKEN="votre_token_ici"
   ```

2. **Lancer le déploiement automatique:**
   ```bash
   # Sur Linux/Mac
   ./deploy_to_spaces.sh

   # Sur Windows
   .\deploy_to_spaces.ps1
   ```

### Méthode Manuelle

1. **Aller sur votre Space HF:** https://huggingface.co/spaces/mohamedsamake8322/sene-disease-api

2. **Uploader ces fichiers:**
   - `app.py`
   - `model_core.py`
   - `f2_model.py`
   - `requirements.txt`
   - `Dockerfile`
   - `README.md`

3. **Le Space va redémarrer automatiquement**

## �📋 API Endpoints

### `GET /`
Health check endpoint

### `GET /health`
Detailed health status

### `GET /version`
Reports the loaded F2 artifact path and model repository.

### `POST /predict`
Predict disease from single image

**Request:**
- `file`: Image file (multipart/form-data)
- `mode`: `auto`, `disease`, `insect`, or `all` (optional)
- `culture`: culture identifier such as `tomato` (optional)
- `unknown_threshold`: confidence cutoff from `0` to `1` (optional; default `0.55`)

**Response:**
```json
{
  "diagnostic": "tomato__healthy",
  "confidence": 0.92,
  "confidence_pct": "92.0%",
  "is_uncertain": false,
  "confidence_threshold": 0.55,
  "top3": [
    {
      "rank": 1,
      "display_name": "tomato__healthy",
      "disease": "tomato__healthy",
      "confidence": 0.92,
      "confidence_pct": "92.0%"
    }
  ],
  "culture_predicted": "tomato",
  "type_predicted": "maladie"
}
```

`confidence` is the softmax score over classes allowed by the selected mode and
crop; it is not a calibrated probability that the image is in-domain. Results
below `unknown_threshold` are marked uncertain. Because F2 is trained only on
its known plant and pest classes, an unrelated image can still receive a high
score. Reliable rejection of people, vehicles, and other unrelated images
requires a separate domain-validation model calibrated on representative
positive and negative photos.

## 🚀 Deployment on Hugging Face Spaces

### Step 1: Create New Space

1. Go to https://huggingface.co/spaces
2. Click **"Create new Space"**
3. Choose:
   - **Space SDK**: Docker
   - **License**: MIT
   - **Name**: `sene-disease-api`

### Step 2: Upload Files

Upload these files to your Space:
- `app.py`
- `model_core.py`
- `f2_model.py`
- `requirements.txt`
- `Dockerfile`
- `README.md`

The model loader reads the F2 checkpoint, metadata, and ordered class list
from the model repository `mohamedsamake8322/maladie-plantes-dinov2`. It
supports these files either at the repository root or under `f2_run1/`.

### Step 3: Configure Space

In your Space settings:
- **Repository**: `mohamedsamake8322/sene-disease-api`
- **Visibility**: Public
- **Hardware**: CPU Basic (free) or GPU if needed

### Step 4: Deploy

The Space will automatically build and deploy using the Dockerfile.

## 🔧 Local Development

```bash
# Install dependencies
pip install -r requirements.txt

# Run locally
uvicorn app:app --reload --host 0.0.0.0 --port 7860

# Test API
curl -X POST "http://localhost:7860/health"
```

## 📊 Integration with Streamlit

Replace your current Streamlit code with:

```python
import requests
import streamlit as st

API_URL = "https://mohamedsamake8322-plant-disease-api.hf.space/predict"

def diagnose_via_api(image_bytes: bytes):
    try:
        response = requests.post(
            API_URL,
            files={"file": ("image.jpg", image_bytes, "image/jpeg")},
            timeout=30
        )
        response.raise_for_status()
        return response.json()
    except Exception as e:
        st.error(f"API Error: {e}")
        return None

# In your Streamlit app
if st.button("Diagnose"):
    result = diagnose_via_api(image_bytes)
    if result:
        st.write(f"**Disease**: {result['predicted_disease']}")
        st.write(f"**Confidence**: {result['predicted_score']:.2%}")
```

## 📈 Performance

- **RAM Usage**: ~400MB (model loaded once)
- **Inference Time**: ~200-500ms per image
- **Concurrent Requests**: 1-2 (limited by HF Spaces free tier)

## 🔒 Security

- Input validation for image files
- Error handling with appropriate HTTP status codes
- No sensitive data exposure

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test locally
5. Submit a pull request

## 📄 License

MIT License - see LICENSE file for details