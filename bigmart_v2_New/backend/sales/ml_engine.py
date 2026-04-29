"""ML inference engine — loads models once, reuses across requests.
Supports: Linear Regression | Random Forest | XGBoost
"""
import os, json, pickle
import numpy as np
import pandas as pd
from django.conf import settings

_cache = {}

# Must match FEATURE_COLS in train_models.py exactly
FEATURE_COLS = [
    'Item_Weight', 'Item_Fat_Content', 'Item_Visibility', 'Item_Type',
    'Item_MRP', 'Outlet_Identifier', 'Outlet_Size', 'Outlet_Location_Type',
    'Outlet_Type', 'Outlet_Age', 'Item_Category', 'MRP_Bucket',
    'Visibility_Ratio', 'Log_MRP', 'Outlet_Age_Sq', 'Weight_per_MRP',
    'Is_Grocery', 'Is_SuperType3', 'Tier_Num', 'MRP_Age_Interaction', 'Vis_MRP',
    'Log_Vis', 'MRP_sq', 'Type3_MRP', 'Grocery_MRP', 'Tier_MRP', 'Age_MRP_sqrt',
]
CAT_COLS = ['Item_Fat_Content', 'Item_Type', 'Outlet_Identifier', 'Outlet_Size',
            'Outlet_Location_Type', 'Outlet_Type', 'Item_Category', 'MRP_Bucket']

# Only Linear Regression uses the RobustScaler
LINEAR_MODELS = {'Linear_Regression'}


def _load():
    if _cache:
        return
    d = settings.ML_MODELS_DIR

    with open(d / 'metadata.json') as f:
        _cache['meta'] = json.load(f)

    with open(d / 'label_encoders.pkl', 'rb') as f:
        _cache['encoders'] = pickle.load(f)

    with open(d / 'scaler.pkl', 'rb') as f:
        _cache['scaler'] = pickle.load(f)

    _cache['models'] = {}
    for fn in os.listdir(d):
        if fn.endswith('.pkl') and fn not in ('label_encoders.pkl', 'scaler.pkl'):
            key = fn.replace('.pkl', '')
            with open(d / fn, 'rb') as f:
                _cache['models'][key] = pickle.load(f)


def available_models():
    """Return list of trained model names (underscore format for form values)."""
    try:
        _load()
        return list(_cache['models'].keys())
    except Exception:
        return ['Linear_Regression', 'Random_Forest', 'XGBoost']


def get_model_results():
    """Return model metrics dict keyed by display name (with spaces)."""
    try:
        _load()
        return _cache['meta'].get('model_results', {})
    except Exception:
        return {}


def get_best_model_name():
    """Return best model name as stored in metadata (may have spaces)."""
    try:
        _load()
        return _cache['meta'].get('best_model', 'XGBoost')
    except Exception:
        return 'XGBoost'


def get_best_model_r2():
    """Return R² score of the best model."""
    try:
        _load()
        best = _cache['meta'].get('best_model', '')
        results = _cache['meta'].get('model_results', {})
        return results.get(best, {}).get('r2', 0.0)
    except Exception:
        return 0.0


def _engineer(row: dict) -> pd.DataFrame:
    fat_map = {'LF': 'Low Fat', 'low fat': 'Low Fat', 'reg': 'Regular'}
    fat = fat_map.get(row['item_fat_content'], row['item_fat_content'])
    if row['item_type'] in ['Health and Hygiene', 'Household', 'Others']:
        fat = 'Non-Edible'

    age    = 2024 - int(row['outlet_establishment_year'])
    mrp    = float(row['item_mrp'])
    vis    = float(row['item_visibility']) if float(row['item_visibility']) > 0 else 0.066
    weight = float(row['item_weight'])
    icat   = str(row.get('item_identifier', 'FD'))[:2] if row.get('item_identifier') else 'FD'

    mrp_bucket  = 'Low' if mrp <= 70 else 'Mid' if mrp <= 135 else 'High' if mrp <= 200 else 'Premium'
    vis_ratio   = vis / 0.066
    log_mrp     = np.log1p(mrp)
    age_sq      = age ** 2
    wt_per_mrp  = weight / (mrp + 1)
    is_grocery  = 1 if row['outlet_type'] == 'Grocery Store' else 0
    is_super3   = 1 if row['outlet_type'] == 'Supermarket Type3' else 0
    tier_num    = {'Tier 1': 1, 'Tier 2': 2, 'Tier 3': 3}.get(row['outlet_location_type'], 2)
    mrp_age     = mrp * age
    vis_mrp     = vis * mrp

    log_vis      = np.log1p(vis)
    mrp_sq       = mrp ** 2
    type3_mrp    = mrp * is_super3
    grocery_mrp  = mrp * is_grocery
    tier_mrp     = tier_num * mrp
    age_mrp_sqrt = np.sqrt(age) * mrp

    return pd.DataFrame([{
        'Item_Weight':          weight,
        'Item_Fat_Content':     fat,
        'Item_Visibility':      vis,
        'Item_Type':            row['item_type'],
        'Item_MRP':             mrp,
        'Outlet_Identifier':    row['outlet_identifier'],
        'Outlet_Size':          row['outlet_size'],
        'Outlet_Location_Type': row['outlet_location_type'],
        'Outlet_Type':          row['outlet_type'],
        'Outlet_Age':           age,
        'Item_Category':        icat,
        'MRP_Bucket':           mrp_bucket,
        'Visibility_Ratio':     vis_ratio,
        'Log_MRP':              log_mrp,
        'Outlet_Age_Sq':        age_sq,
        'Weight_per_MRP':       wt_per_mrp,
        'Is_Grocery':           is_grocery,
        'Is_SuperType3':        is_super3,
        'Tier_Num':             tier_num,
        'MRP_Age_Interaction':  mrp_age,
        'Vis_MRP':              vis_mrp,
        'Log_Vis':              log_vis,
        'MRP_sq':               mrp_sq,
        'Type3_MRP':            type3_mrp,
        'Grocery_MRP':          grocery_mrp,
        'Tier_MRP':             tier_mrp,
        'Age_MRP_sqrt':         age_mrp_sqrt,
    }])


def predict(input_data: dict, model_name: str = None) -> dict:
    _load()

    # Resolve model key: stored as underscored filename stem
    # model_name may come in as "Random Forest", "Random_Forest", or "XGBoost"
    if not model_name:
        raw_best = get_best_model_name()
        key = raw_best.replace(' ', '_')
    else:
        key = model_name.replace(' ', '_')

    if key not in _cache['models']:
        # Fallback: pick model with highest R²
        meta_results = _cache['meta'].get('model_results', {})
        if meta_results:
            best_display = max(meta_results, key=lambda k: meta_results[k]['r2'])
            key = best_display.replace(' ', '_')
        else:
            key = list(_cache['models'].keys())[0]

    # Get display name and R² for the chosen model
    display_name = key.replace('_', ' ')
    meta_results = _cache['meta'].get('model_results', {})
    model_r2     = meta_results.get(display_name, {}).get('r2', 0.0)

    df = _engineer(input_data)

    for col in CAT_COLS:
        if col not in df.columns:
            continue
        le = _cache['encoders'].get(col)
        if le:
            classes = list(le.classes_)
            val = str(df[col].iloc[0])
            val = val if val in classes else classes[0]
            df[col] = le.transform([val])

    X = df[FEATURE_COLS].values
    if key in LINEAR_MODELS:
        X = _cache['scaler'].transform(X)

    pred = float(_cache['models'][key].predict(X)[0])
    pred = max(33.29, pred)

    return {
        'predicted_sales': round(pred, 2),
        'model_used':      display_name,
        'model_r2':        round(model_r2, 4),
    }