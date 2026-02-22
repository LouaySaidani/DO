from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pandas as pd
import numpy as np
import joblib
import uvicorn
from fastapi.middleware.cors import CORSMiddleware
import shap
import warnings
import os

warnings.filterwarnings("ignore")

app = FastAPI(title="Ultimate Insurance AI Dashboard")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 1. LOAD MODEL & SHAP EXPLAINER
try:
    if not os.path.exists("model.pkl"):
        raise FileNotFoundError("model.pkl is missing!")
        
    ARTIFACT = joblib.load("model.pkl")
    MODEL = ARTIFACT["model"]
    FEAT_COLS = ARTIFACT["feature_cols"]
    LABEL_ENCODERS = ARTIFACT["label_encoders"]
    CAT_COLS = ARTIFACT.get("categorical_cols", [])
    
    # Initialize SHAP TreeExplainer
    EXPLAINER = shap.TreeExplainer(MODEL)
    print("🚀 Model and SHAP Explainer loaded successfully!")
except Exception as e:
    print(f"❌ Initialization Error: {e}")
    MODEL = None
    EXPLAINER = None

BUNDLE_INFO = {
    0: {"name": "Auto Comprehensive", "desc": "Couverture complète : Collision, vol et dommages.", "icon": "🚗"},
    1: {"name": "Auto Liability Basic", "desc": "Responsabilité civile standard pour la conduite.", "icon": "🛡️"},
    2: {"name": "Basic Health", "desc": "Pack santé essentiel pour une couverture de base.", "icon": "🏥"},
    3: {"name": "Family Comprehensive", "desc": "Sérénité totale pour toute votre famille.", "icon": "👨‍👩‍👧‍👦"},
    4: {"name": "Health Dental Vision", "desc": "Soins spécifiques : Optique et Dentaire inclus.", "icon": "🦷"},
    5: {"name": "Home Premium", "desc": "Protection d'élite pour les propriétés de luxe.", "icon": "🏰"},
    6: {"name": "Home Standard", "desc": "Protection robuste pour votre résidence principale.", "icon": "🏠"},
    7: {"name": "Premium Health Life", "desc": "Le duo gagnant : Santé et Vie à haut niveau.", "icon": "💎"},
    8: {"name": "Renter Basic", "desc": "Couverture des biens essentiels pour locataires.", "icon": "🏢"},
    9: {"name": "Renter Premium", "desc": "Services VIP et protection haut de gamme locative.", "icon": "🏙️"},
}

class UserProfile(BaseModel):
    Age: int = Field(38, ge=18, le=100)
    Estimated_Annual_Income: float = Field(72000, ge=0)
    Adult_Dependents: int = Field(1, ge=0)
    Child_Dependents: int = Field(2, ge=0)
    Infant_Dependents: int = Field(0, ge=0)
    Vehicles_on_Policy: int = Field(1, ge=1)
    Previous_Claims_Filed: int = Field(0, ge=0)
    Policy_Cancelled_Post_Purchase: int = Field(0, ge=0)
    Custom_Riders_Requested: int = Field(1, ge=0)
    Underwriting_Processing_Days: int = Field(5, ge=0)
    Days_Since_Quote: int = Field(2, ge=0)
    Previous_Policy_Duration_Months: int = Field(24, ge=0)
    Region_Code: str = "Region_1"
    Broker_Agency_Type: str = "Standard"
    Deductible_Tier: str = "Standard"
    Acquisition_Channel: str = "Online"
    Payment_Schedule: str = "Monthly"
    Employment_Status: str = "Employed"
    Policy_Start_Month: str = "January"

def apply_fe(df):
    df = df.copy()
    df['Total_Dependents'] = df['Adult_Dependents'] + df['Child_Dependents'] + df['Infant_Dependents']
    df['Income_Per_Dependent'] = df['Estimated_Annual_Income'] / (df['Total_Dependents'] + 1)
    df['Policy_Duration_Years'] = df['Previous_Policy_Duration_Months'] / 12.0
    df['Has_Prior_Claims'] = (df['Previous_Claims_Filed'] > 0).astype(int)
    df['Is_High_Risk'] = ((df['Has_Prior_Claims'] == 1) & (df['Policy_Cancelled_Post_Purchase'] == 1)).astype(int)
    
    # Avoid hardcoded medians from training (dynamic but stable)
    income_thresh = ARTIFACT.get('fill_values_num', {}).get('Estimated_Annual_Income', 50000)
    df['Is_Premium_Client'] = ((df['Estimated_Annual_Income'] > income_thresh) & (df['Custom_Riders_Requested'] > 1)).astype(int)
    
    df['Vehicle_per_Adult'] = df['Vehicles_on_Policy'] / (df['Adult_Dependents'] + 1)
    df['Processing_Time_Ratio'] = df['Underwriting_Processing_Days'] / (df['Days_Since_Quote'] + 1)
    return df

@app.post("/predict")
async def predict(profile: UserProfile):
    if MODEL is None or EXPLAINER is None:
         raise HTTPException(status_code=500, detail="Moteur d'IA non initialisé.")
    
    # 2. PREPROCESS
    df = pd.DataFrame([profile.dict()])
    df_fe = apply_fe(df)
    
    # Encoding
    for col in CAT_COLS:
        if col in df_fe.columns:
            le = LABEL_ENCODERS.get(col)
            if le:
                val = str(df_fe[col].iloc[0])
                df_fe[col] = le.transform([val])[0] if val in le.classes_ else -1
    
    # Column synchronization
    for col in FEAT_COLS:
        if col not in df_fe.columns:
            df_fe[col] = ARTIFACT.get("fill_values_num", {}).get(col, 
                        ARTIFACT.get("fill_values_cat", {}).get(col, 0))

    X = df_fe[FEAT_COLS]
    
    # 3. PREDICT
    bundle_id = int(MODEL.predict(X)[0])
    probs = MODEL.predict_proba(X)[0]
    confidence = float(np.max(probs))
    
    # 4. EXPLAIN (SHAP) - HYPER ROBUST
    influences = []
    class_shaps = np.zeros(len(FEAT_COLS))
    try:
        shaps = EXPLAINER.shap_values(X)
        
        # Check if output is list (LGBM multi) or array
        if isinstance(shaps, list):
            # shaps[class_index][sample_index]
            target_idx = bundle_id if bundle_id < len(shaps) else 0
            class_shaps = shaps[target_idx][0]
        else:
            # shaps has shape (samples, features) or (samples, classes, features)
            if len(shaps.shape) == 3: # (samples, classes, features)
                target_idx = bundle_id if bundle_id < shaps.shape[1] else 0
                class_shaps = shaps[0, target_idx, :]
            elif len(shaps.shape) == 2: # (samples, features) - likely binary or sum
                class_shaps = shaps[0]
        
        top_indices = np.argsort(np.abs(class_shaps))[-5:]
        for feat_idx in top_indices:
            influences.append({
                "feature": FEAT_COLS[feat_idx].replace("_", " "),
                "impact": float(class_shaps[feat_idx]),
            })
    except Exception as e:
        print(f"⚠️ Explainer Error: {e}")
        influences = [{"feature": "Facteur Général", "impact": 0.5}]

    # 5. DYNAMIC INSIGHTS
    top_feat = FEAT_COLS[np.argmax(np.abs(class_shaps))] if len(class_shaps) > 0 else ""
    insights = {
        "Estimated_Annual_Income": "Vos revenus confortables favorisent un pack premium avec garanties étendues.",
        "Total_Dependents": "Votre structure familiale est la priorité : protection santé et vie maximale recommandée.",
        "Previous_Claims_Filed": "Votre historique nécessite un pack avec assistance 24/7 et franchise réduite.",
        "Age": "Votre maturité de profil permet d'accéder à des tarifs préférentiels sur ce bundle."
    }
    insight_text = insights.get(top_feat, "Ce pack offre le meilleur rapport protection/prix pour votre profil actuel.")

    return {
        "status": "success",
        "bundle_id": bundle_id,
        "recommendation": BUNDLE_INFO.get(bundle_id, {"name": "Insurance Pack", "desc": "Analyse terminée.", "icon": "🛡️"}),
        "confidence": round(confidence * 100, 1),
        "explanation": influences,
        "insight": insight_text,
        "raw_stats": {
            "risk_score": round(float(np.sum(np.abs(class_shaps))), 2) if len(class_shaps) > 0 else 0.0
        }
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
