import joblib
import pandas as pd
from datetime import datetime

def load_model(model_path: str):
    return joblib.load(model_path)

def predict_fault(model, input_data: dict):
    """
    Predict fault_type, confidence, and action with professional output formatting.
    """
    df = pd.DataFrame([input_data])
    df = pd.get_dummies(df, columns=["weather"], drop_first=True)

    # Align with model features
    all_features = model.feature_names_in_
    df = df.reindex(columns=all_features, fill_value=0)

    prediction = model.predict(df)[0]
    confidence = max(model.predict_proba(df)[0]) * 100
    confidence_rounded = round(confidence, 2)

    # === Fault-specific Recommended Actions with detailed descriptions ===
    fault_actions = {
        "animal_contact": {
            "action": "Immediate inspection and animal clearance",
            "priority": "High",
            "details": "Check for animal remains, inspect insulation, verify line integrity"
        },
        "tree_fall": {
            "action": "Tree removal and line restoration",
            "priority": "Critical",
            "details": "Clear vegetation, assess structural damage, restore power safely"
        },
        "line_cut": {
            "action": "Emergency line repair",
            "priority": "Critical",
            "details": "Isolate section, deploy repair crew, ensure safety protocols"
        },
        "pole_damage": {
            "action": "Pole replacement/repair",
            "priority": "High",
            "details": "Structural assessment, crew deployment, temporary support if needed"
        },
        "lightning": {
            "action": "Surge protection inspection",
            "priority": "Medium",
            "details": "Check arrestors, grounding systems, insulation integrity"
        },
        "short_circuit": {
            "action": "Fault isolation and restoration",
            "priority": "High",
            "details": "Identify fault location, isolate section, systematic restoration"
        },
        "normal": {
            "action": "Routine monitoring",
            "priority": "Low",
            "details": "Continue standard operational procedures"
        }
    }
    
    fault_info = fault_actions.get(prediction.lower(), {
        "action": "General inspection required",
        "priority": "Medium",
        "details": "Perform comprehensive system check"
    })

    # === Professional Status Messages ===
    if prediction.lower() == "normal":
        status = "SYSTEM NORMAL - All parameters within acceptable ranges"
        return None, None, status, fault_info
    else:
        if confidence > 90:
            status = f"CRITICAL FAULT DETECTED - {prediction.replace('_', ' ').title()}"
        elif confidence > 70:
            status = f"MAJOR FAULT DETECTED - {prediction.replace('_', ' ').title()}"
        else:
            status = f"MINOR FAULT DETECTED - {prediction.replace('_', ' ').title()}"
        
        return prediction, confidence_rounded, status, fault_info