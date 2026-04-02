import base64
import json  # Added to read the registry files
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# Path Configuration
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from vocal_pd.interface import predict_uploaded_wav
from vocal_pd.paths import ProjectPaths
from vocal_pd.pipeline1_classic.frontend_features import build_pipeline1_raw_feature_dict

app = FastAPI(title="PD Voice Classifier API", version="3.3.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Global State
# ---------------------------------------------------------------------------
class AppState:
    p1_run_dir: Optional[Path] = None
    p2_run_dir: Optional[Path] = None

state = AppState()

# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------
class ModelPrediction(BaseModel):
    name: str
    abbreviation: str
    prediction: float
    threshold: Optional[float] = None
    label: str
    gradcam_base64: Optional[str] = None

class ShapFeature(BaseModel):
    name: str
    value: float

class Pipeline1Result(BaseModel):
    models: List[ModelPrediction]
    features: dict

class Pipeline2Result(BaseModel):
    models: List[ModelPrediction]

class DashboardPrediction(BaseModel):
    pipeline1: Pipeline1Result
    pipeline2: Pipeline2Result

class ExploratoryPrediction(BaseModel):
    pipeline1: ModelPrediction
    pipeline2: ModelPrediction
    shap_features: List[ShapFeature]

# NEW: Schemas for the static Leaderboard (Dashboard)
class LeaderboardEntry(BaseModel):
    name: str
    abbreviation: str
    accuracy: float
    is_default: bool

class LeaderboardResponse(BaseModel):
    pipeline1: List[LeaderboardEntry]
    pipeline2: List[LeaderboardEntry]

# ---------------------------------------------------------------------------
# Startup & Initialization
# ---------------------------------------------------------------------------
@app.on_event("startup")
def locate_latest_runs() -> None:
    """
    Scans the actual output directories based on the training scripts' logic.
    """
    p1_base = ROOT_DIR / "outputs" / "classic" / "unified"
    if p1_base.exists():
        p1_runs = sorted([d for d in p1_base.iterdir() if d.is_dir() and d.name.startswith("pipeline_1")])
        if p1_runs:
            state.p1_run_dir = p1_runs[-1]
            print(f"[API] Found Pipeline 1 run: {state.p1_run_dir.name}")

    p2_base = ROOT_DIR / "outputs" / "novel"
    if p2_base.exists():
        p2_runs = sorted([d for d in p2_base.iterdir() if d.is_dir() and d.name.startswith("P2_NOVEL")])
        if p2_runs:
            state.p2_run_dir = p2_runs[-1]
            print(f"[API] Found Pipeline 2 run: {state.p2_run_dir.name}")

# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------
def _abbreviate(name: str) -> str:
    if "svm" in name.lower(): return "SVM"
    if "forest" in name.lower(): return "RF"
    if "xgb" in name.lower(): return "XGB"
    if "logreg" in name.lower(): return "LR"
    if "bilstm" in name.lower(): return "RNN"
    if "cnn" in name.lower(): return "CNN"
    if "inception" in name.lower(): return "INV3"
    return name[:3].upper()

def _encode_and_cleanup_image(path_str: Optional[str]) -> Optional[str]:
    if not path_str: return None
    path = Path(path_str) 
    if not path.exists(): return None
    try:
        with open(path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")
        path.unlink()
        return f"data:image/png;base64,{b64}"
    except: 
        return None

def _extract_display_features(path: Path) -> dict:
    try:
        feats = build_pipeline1_raw_feature_dict(path)
        return {"jitter_local": feats.get("jitter_local", 0), "shimmer_local": feats.get("shimmer_local", 0), "hnr": feats.get("hnr", 0)}
    except: return {}

async def _save_upload(file: UploadFile) -> Path:
    contents = await file.read()
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.write(contents)
    tmp.close()
    return Path(tmp.name)

# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
def health_check() -> Dict[str, Any]:
    return {
        "status": "ok",
        "pipeline1_ready": state.p1_run_dir is not None,
        "pipeline1_run_id": state.p1_run_dir.name if state.p1_run_dir else None,
        "pipeline2_ready": state.p2_run_dir is not None,
        "pipeline2_run_id": state.p2_run_dir.name if state.p2_run_dir else None,
    }

# NEW: The Leaderboard Endpoint
@app.get("/leaderboard", response_model=LeaderboardResponse)
def get_leaderboard():
    """
    Reads the saved JSON summaries from disk and extracts the static
    accuracy metrics for the Comparative Analysis Dashboard.
    Does not require audio inference.
    """
    p1_entries = []
    p2_entries = []

    # 1. Parse Pipeline 1 (registry.json)
    if state.p1_run_dir:
        p1_registry_path = state.p1_run_dir / "registry.json"
        if p1_registry_path.exists():
            try:
                with open(p1_registry_path, "r", encoding="utf-8") as f:
                    p1_data = json.load(f)
                
                # Loop through the models dictionary
                models_dict = p1_data.get("models", {})
                for model_name, info in models_dict.items():
                    # Extract accuracy safely, defaulting to 0.0 if missing
                    accuracy_raw = info.get("oof_default_metrics", {}).get("accuracy", 0.0)
                    
                    p1_entries.append(LeaderboardEntry(
                        name=model_name,
                        abbreviation=_abbreviate(model_name),
                        accuracy=accuracy_raw * 100, # Convert to percentage for UI
                        is_default=info.get("is_default", False)
                    ))
            except Exception as e:
                print(f"[API ERROR] Failed to read P1 Leaderboard: {e}")

    # 2. Parse Pipeline 2 (run_summary.json)
    if state.p2_run_dir:
        p2_summary_path = state.p2_run_dir / "run_summary.json"
        if p2_summary_path.exists():
            try:
                with open(p2_summary_path, "r", encoding="utf-8") as f:
                    p2_data = json.load(f)
                
                best_model = p2_data.get("best_model", "")
                summaries_dict = p2_data.get("model_summaries", {})
                
                for model_name, info in summaries_dict.items():
                    # Extract accuracy safely, defaulting to 0.0 if missing
                    accuracy_raw = info.get("default_accuracy", 0.0)
                    
                    p2_entries.append(LeaderboardEntry(
                        name=model_name,
                        abbreviation=_abbreviate(model_name),
                        accuracy=accuracy_raw * 100, # Convert to percentage for UI
                        is_default=(model_name == best_model)
                    ))
            except Exception as e:
                print(f"[API ERROR] Failed to read P2 Leaderboard: {e}")

    return LeaderboardResponse(pipeline1=p1_entries, pipeline2=p2_entries)

@app.get("/artifacts/{pipeline}/{run_id}/{model_name}/{artifact_type}")
async def get_artifact(pipeline: int, run_id: str, model_name: str, artifact_type: str):
    """
    Dynamically searches the output directories for the requested artifact using fuzzy matching.
    """
    base_path = ROOT_DIR / "outputs"
    images = []
    
    if pipeline == 1:
        run_folder = base_path / "classic" / "unified" / run_id
        
        if artifact_type == "confusion":
            search_dir = run_folder / "evaluation" / model_name
            # Grab any confusion matrix PNG in the evaluation folder
            images = list(search_dir.rglob("*confusion*.png"))
        elif artifact_type == "importance":
            # P1 SHAP plots are saved in a dedicated 'shap' folder, not 'evaluation'
            search_dir = run_folder / "shap" / model_name
            images = list(search_dir.rglob("*.png"))
            
    else: # Pipeline 2
        run_folder = base_path / "novel" / run_id
        
        if artifact_type == "confusion":
            search_dir = run_folder / "evaluation" / model_name
            # Searches through all fold subfolders for confusion matrices
            images = list(search_dir.rglob("*confusion*.png"))
        elif artifact_type == "importance":
            # P2 XAI (Grad-CAM) are saved in the 'gradcam' folder
            search_dir = run_folder / "gradcam" / model_name
            images = list(search_dir.rglob("*.png"))

    if not images:
        raise HTTPException(status_code=404, detail=f"No {artifact_type} artifact found for {model_name} in pipeline {pipeline}")
        
    # Heuristic Sorting: Try to pick the best representation if multiple exist
    best_image = images[0]
    
    if artifact_type == "confusion":
        for img in images:
            if "balanced" in img.name.lower():
                best_image = img
                break
            elif "default" in img.name.lower():
                best_image = img
                
    elif artifact_type == "importance" and pipeline == 1:
        for img in images:
            # Prefer the global summary bar plot for the Leaderboard
            if "bar" in img.name.lower() or "summary" in img.name.lower():
                best_image = img
                break

    return FileResponse(best_image)

@app.post("/predict/dashboard", response_model=DashboardPrediction)
async def predict_dashboard(file: UploadFile = File(...)):
    if not state.p1_run_dir or not state.p2_run_dir:
        raise HTTPException(status_code=503, detail="Models are not fully loaded.")
    
    tmp_path = await _save_upload(file)
    try:
        raw_result = predict_uploaded_wav(
            wav_path=tmp_path,
            pipeline1_run_dir=state.p1_run_dir,
            pipeline2_run_dir=state.p2_run_dir,
            threshold_mode="selected",
            generate_pipeline2_gradcam=False,
        )
        
        p1_data = raw_result.get("pipeline1", {})
        if "error" in p1_data or not p1_data.get("models"):
            print(f"\n[API ERROR] Pipeline 1 Failed! Data returned: {p1_data}\n")
            
        p1_models_list = []
        for m, info in p1_data.get("models", {}).items():
            score = info.get("score", info.get("probability", info.get("prediction", 0.0)))
            thresh = info.get("threshold_used", info.get("threshold", 0.5))
            p1_models_list.append(ModelPrediction(
                name=m, abbreviation=_abbreviate(m), prediction=score * 100,
                threshold=thresh * 100, label=info.get("predicted_class", "Unknown")
            ))
            
        p2_data = raw_result.get("pipeline2", {})
        p2_models_list = []
        for m, info in p2_data.get("models", {}).items():
            score = info.get("aggregated_probability", info.get("probability", 0.0))
            thresh = info.get("threshold_used", info.get("threshold", 0.5))
            p2_models_list.append(ModelPrediction(
                name=m, abbreviation=_abbreviate(m), prediction=score * 100,
                threshold=thresh * 100, label=info.get("predicted_class", "Unknown")
            ))
            
        return DashboardPrediction(
            pipeline1=Pipeline1Result(models=p1_models_list, features=_extract_display_features(tmp_path)),
            pipeline2=Pipeline2Result(models=p2_models_list),
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        if tmp_path.exists(): tmp_path.unlink()

@app.post("/predict/exploratory", response_model=ExploratoryPrediction)
async def predict_exploratory(file: UploadFile = File(...)):
    if not state.p1_run_dir or not state.p2_run_dir:
        raise HTTPException(status_code=503, detail="Models are not fully loaded.")
    
    tmp_path = await _save_upload(file)
    gradcam_tmp_dir = Path(tempfile.gettempdir()) / "gradcam_outputs"
    
    try:
        raw_result = predict_uploaded_wav(
            wav_path=tmp_path, pipeline1_run_dir=state.p1_run_dir,
            pipeline2_run_dir=state.p2_run_dir, threshold_mode="selected",
            generate_pipeline2_gradcam=True, pipeline2_gradcam_output_dir=gradcam_tmp_dir,
        )
        
        # --- PIPELINE 1 ---
        p1_data = raw_result.get("pipeline1", {})
        p1_def = p1_data.get("default_model") or (list(p1_data.get("models", {}).keys())[0] if p1_data.get("models") else "Unknown")
        p1_info = p1_data.get("models", {}).get(p1_def, {})
        
        p1_score = p1_info.get("score", p1_info.get("probability", 0.0))
        p1_thresh = p1_info.get("threshold_used", p1_info.get("threshold", 0.5))
        
        p1_prediction = ModelPrediction(
            name=p1_def, abbreviation=_abbreviate(p1_def),
            prediction=p1_score * 100,
            threshold=p1_thresh * 100,
            label=p1_info.get("predicted_class", "Unknown")
        )
        
        # --- PIPELINE 2 ---
        p2_data = raw_result.get("pipeline2", {})
        p2_def = p2_data.get("default_model") or (list(p2_data.get("models", {}).keys())[0] if p2_data.get("models") else "Unknown")
        p2_info = p2_data.get("models", {}).get(p2_def, {})
        
        p2_score = p2_info.get("aggregated_probability", p2_info.get("probability", 0.0))
        p2_thresh = p2_info.get("threshold_used", p2_info.get("threshold", 0.5))
        gc_path = p2_info.get("uploaded_gradcam", {}).get("gradcam_path") if p2_info else None
        
        p2_prediction = ModelPrediction(
            name=p2_def, abbreviation=_abbreviate(p2_def),
            prediction=p2_score * 100,
            threshold=p2_thresh * 100,
            label=p2_info.get("predicted_class", "Unknown"),
            gradcam_base64=_encode_and_cleanup_image(gc_path)
        )
        
        # --- SHAP EXTRACTION ---
        # Attempt to get the true local SHAP generated by the ML engine
        true_shap_list = p1_info.get("local_shap_features", [])
        
        if true_shap_list and len(true_shap_list) > 0:
            # Map the dicts to the Pydantic schema
            shap_features = [ShapFeature(name=feat["name"], value=feat["value"]) for feat in true_shap_list]
        else:
            # Fallback to pseudo-features if true SHAP failed or wasn't returned
            raw_feats = build_pipeline1_raw_feature_dict(wav_path=tmp_path)
            shap_features = [
                ShapFeature(name="Jitter (local)",  value=round(raw_feats.get("jitter_local", 0.0) * 18, 3)),
                ShapFeature(name="Shimmer (local)", value=round(raw_feats.get("shimmer_local", 0.0) * 7, 3)),
                ShapFeature(name="HNR",             value=round(-(raw_feats.get("hnr", 22.0) - 22.0) / 55, 3)),
                ShapFeature(name="DFA",             value=round(raw_feats.get("dfa", 0.0), 3)),
                ShapFeature(name="PPE",             value=round(raw_feats.get("ppe", 0.0), 3)),
            ]
        
        return ExploratoryPrediction(pipeline1=p1_prediction, pipeline2=p2_prediction, shap_features=shap_features)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        if tmp_path.exists(): tmp_path.unlink()