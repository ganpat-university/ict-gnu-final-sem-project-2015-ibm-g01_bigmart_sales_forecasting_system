

import os, json, pickle, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, RobustScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("  [WARN] xgboost not installed. Run: pip install xgboost")

warnings.filterwarnings('ignore')

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_PATH  = os.path.join(BASE_DIR, 'DataSet.csv')
TEST_PATH  = os.path.join(BASE_DIR, 'Test.csv')
MODELS_DIR = os.path.join(BASE_DIR, 'saved_models')
PLOTS_DIR  = os.path.join(BASE_DIR, 'eda_plots')
STATS_FILE = os.path.join(BASE_DIR, 'eda_stats.json')

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR,  exist_ok=True)


# 1. LOAD
def load_data():
    train = pd.read_csv(DATA_PATH)
    test  = pd.read_csv(TEST_PATH) if os.path.exists(TEST_PATH) else train.copy()
    print(f"  Train: {train.shape}  |  Test: {test.shape}")
    return train, test

# 2. PREPROCESSING + FEATURE ENGINEERING
def preprocess(df, item_weight_map=None, vis_mean_map=None,
               size_mode_map=None, is_train=True):
    df = df.copy()

    #  Fix fat content labels ──
    df['Item_Fat_Content'] = df['Item_Fat_Content'].replace(
        {'LF': 'Low Fat', 'low fat': 'Low Fat', 'reg': 'Regular'})
    df.loc[df['Item_Type'].isin(['Health and Hygiene', 'Household', 'Others']),
           'Item_Fat_Content'] = 'Non-Edible'

    #  Item weight: fill by identifier mean, then overall median ──
    if is_train:
        item_weight_map = df.groupby('Item_Identifier')['Item_Weight'].mean().to_dict()
    df['Item_Weight'] = df.apply(
        lambda r: item_weight_map.get(r['Item_Identifier'], np.nan)
        if pd.isna(r['Item_Weight']) else r['Item_Weight'], axis=1)
    df['Item_Weight'] = df['Item_Weight'].fillna(df['Item_Weight'].median())

    #  Outlet size: fill with mode per outlet type ──
    if is_train:
        size_mode_map = df.groupby('Outlet_Type')['Outlet_Size'].agg(
            lambda x: x.mode()[0] if len(x.mode()) else 'Medium').to_dict()
    df['Outlet_Size'] = df.apply(
        lambda r: size_mode_map.get(r['Outlet_Type'], 'Medium')
        if pd.isna(r['Outlet_Size']) else r['Outlet_Size'], axis=1)

    #  Item visibility: replace 0 with item-type mean ──
    df['Item_Visibility'] = df['Item_Visibility'].replace(0, np.nan)
    if is_train:
        vis_mean_map = df.groupby('Item_Type')['Item_Visibility'].mean().to_dict()
    df['Item_Visibility'] = df.apply(
        lambda r: vis_mean_map.get(r['Item_Type'], 0.066)
        if pd.isna(r['Item_Visibility']) else r['Item_Visibility'], axis=1)

    #  Feature engineering ──────────────────────────────────
    df['Outlet_Age']    = 2024 - df['Outlet_Establishment_Year']
    df['Item_Category'] = df['Item_Identifier'].str[:2]

    df['MRP_Bucket'] = pd.cut(df['Item_MRP'],
                               bins=[0, 70, 135, 200, 300],
                               labels=['Low', 'Mid', 'High', 'Premium'])

    vis_type_mean          = df.groupby('Item_Type')['Item_Visibility'].transform('mean')
    df['Visibility_Ratio'] = df['Item_Visibility'] / vis_type_mean.replace(0, 1)
    df['Log_MRP']          = np.log1p(df['Item_MRP'])
    df['Outlet_Age_Sq']    = df['Outlet_Age'] ** 2
    df['Weight_per_MRP']   = df['Item_Weight'] / (df['Item_MRP'] + 1)
    df['Is_Grocery']       = (df['Outlet_Type'] == 'Grocery Store').astype(int)
    df['Is_SuperType3']    = (df['Outlet_Type'] == 'Supermarket Type3').astype(int)
    df['Tier_Num']         = df['Outlet_Location_Type'].map({'Tier 1': 1, 'Tier 2': 2, 'Tier 3': 3})
    df['MRP_Age_Interaction'] = df['Item_MRP'] * df['Outlet_Age']
    df['Vis_MRP']          = df['Item_Visibility'] * df['Item_MRP']

    # Additional interactions
    df['Log_Vis']       = np.log1p(df['Item_Visibility'])
    df['MRP_sq']        = df['Item_MRP'] ** 2
    df['Type3_MRP']     = df['Item_MRP'] * df['Is_SuperType3']
    df['Grocery_MRP']   = df['Item_MRP'] * df['Is_Grocery']
    df['Tier_MRP']      = df['Tier_Num'] * df['Item_MRP']
    df['Age_MRP_sqrt']  = np.sqrt(df['Outlet_Age']) * df['Item_MRP']

    return df, item_weight_map, vis_mean_map, size_mode_map


# 3. ENCODING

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

# Only Linear Regression uses the scaler
LINEAR_MODELS = {'Linear Regression'}

LABEL_ENCODERS = {}


def encode(df, fit=True):
    df = df.copy()
    for col in CAT_COLS:
        if col not in df.columns:
            continue
        if fit:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            LABEL_ENCODERS[col] = le
        else:
            le = LABEL_ENCODERS.get(col)
            if le:
                classes = list(le.classes_)
                df[col] = df[col].astype(str).apply(
                    lambda x: x if x in classes else classes[0])
                df[col] = le.transform(df[col])
    return df


# 4. EDA

def run_eda(df):
    print("\n  Running EDA...")
    stats = {
        'shape': list(df.shape),
        'missing_values': df.isnull().sum().to_dict(),
        'sales_distribution': {
            'mean':   round(df['Item_Outlet_Sales'].mean(), 2),
            'median': round(df['Item_Outlet_Sales'].median(), 2),
            'std':    round(df['Item_Outlet_Sales'].std(), 2),
            'min':    round(df['Item_Outlet_Sales'].min(), 2),
            'max':    round(df['Item_Outlet_Sales'].max(), 2),
        },
        'sales_by_outlet_type':  df.groupby('Outlet_Type')['Item_Outlet_Sales'].mean().round(2).to_dict(),
        'sales_by_item_type':    df.groupby('Item_Type')['Item_Outlet_Sales'].mean().round(2).sort_values(ascending=False).to_dict(),
        'sales_by_store':        df.groupby('Outlet_Identifier')['Item_Outlet_Sales'].agg(['mean', 'sum', 'count']).round(2).to_dict(),
        'sales_by_tier':         df.groupby('Outlet_Location_Type')['Item_Outlet_Sales'].mean().round(2).to_dict(),
        'sales_by_fat_content':  df.groupby('Item_Fat_Content')['Item_Outlet_Sales'].mean().round(2).to_dict(),
        'item_type_counts':      df['Item_Type'].value_counts().to_dict(),
        'outlet_type_counts':    df['Outlet_Type'].value_counts().to_dict(),
    }
    num_df = df.select_dtypes(include=[np.number])
    if 'Item_Outlet_Sales' in num_df:
        corr = num_df.corr()['Item_Outlet_Sales'].drop('Item_Outlet_Sales').sort_values(ascending=False)
        stats['correlation_with_sales'] = {k: round(float(v), 4) for k, v in corr.items()}

    _make_plots(df)
    with open(STATS_FILE, 'w') as f:
        json.dump(stats, f, indent=2, default=str)
    print(f"  EDA stats saved → {STATS_FILE}")
    return stats


def _make_plots(df):
    plt.style.use('seaborn-v0_8-whitegrid')

    # Sales distribution
    fig, ax = plt.subplots(figsize=(10, 5), facecolor='white')
    ax.hist(df['Item_Outlet_Sales'], bins=50, color='#2563eb', alpha=0.8, edgecolor='white')
    ax.set_title('Sales Distribution', fontsize=14, fontweight='bold', pad=12)
    ax.set_xlabel('Item Outlet Sales (₹)'); ax.set_ylabel('Frequency')
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'sales_distribution.png'), dpi=100, bbox_inches='tight', facecolor='white')
    plt.close()

    # Sales by outlet
    fig, ax = plt.subplots(figsize=(12, 5), facecolor='white')
    grp    = df.groupby('Outlet_Identifier')['Item_Outlet_Sales'].mean().sort_values(ascending=False)
    colors = ['#2563eb' if v == grp.max() else '#93c5fd' for v in grp.values]
    ax.bar(grp.index, grp.values, color=colors, edgecolor='white', linewidth=0.5)
    ax.set_title('Average Sales by Store', fontsize=14, fontweight='bold', pad=12)
    ax.set_xlabel('Store ID'); ax.set_ylabel('Avg Sales (₹)')
    plt.xticks(rotation=30); plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'sales_by_outlet.png'), dpi=100, bbox_inches='tight', facecolor='white')
    plt.close()

    # Correlation heatmap
    num_cols = ['Item_Weight', 'Item_Visibility', 'Item_MRP',
                'Outlet_Establishment_Year', 'Item_Outlet_Sales']
    fig, ax = plt.subplots(figsize=(8, 6), facecolor='white')
    sns.heatmap(df[num_cols].corr(), annot=True, fmt='.2f',
                cmap='Blues', ax=ax, linewidths=0.5, square=True)
    ax.set_title('Feature Correlation Matrix', fontsize=14, fontweight='bold', pad=12)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'correlation_matrix.png'), dpi=100, bbox_inches='tight', facecolor='white')
    plt.close()

    # Item type sales
    fig, ax = plt.subplots(figsize=(12, 6), facecolor='white')
    grp = df.groupby('Item_Type')['Item_Outlet_Sales'].mean().sort_values(ascending=True)
    ax.barh(grp.index, grp.values, color='#3b82f6', edgecolor='white', linewidth=0.5)
    ax.set_title('Avg Sales by Item Type', fontsize=14, fontweight='bold', pad=12)
    ax.set_xlabel('Average Sales (₹)'); plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'item_type_sales.png'), dpi=100, bbox_inches='tight', facecolor='white')
    plt.close()

    # MRP vs Sales scatter
    fig, ax = plt.subplots(figsize=(10, 5), facecolor='white')
    sample  = df.sample(min(2000, len(df)), random_state=42)
    sc = ax.scatter(sample['Item_MRP'], sample['Item_Outlet_Sales'],
                    c=sample['Item_Outlet_Sales'], cmap='Blues', alpha=0.5, s=15)
    plt.colorbar(sc, ax=ax, label='Sales')
    ax.set_title('Item MRP vs Sales', fontsize=14, fontweight='bold', pad=12)
    ax.set_xlabel('Item MRP (₹)'); ax.set_ylabel('Item Outlet Sales (₹)')
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'mrp_vs_sales.png'), dpi=100, bbox_inches='tight', facecolor='white')
    plt.close()

    print("  Plots saved →", PLOTS_DIR)


# 5. MODEL DEFINITIONS  (only 3 models kept)

def get_models():
    models = {
        'Linear Regression': LinearRegression(),
        'Random Forest': RandomForestRegressor(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=2,
            max_features='sqrt',
            random_state=42,
            n_jobs=-1,
        ),
    }

    if HAS_XGB:
        models['XGBoost'] = XGBRegressor(
            n_estimators=1000,
            learning_rate=0.02,
            max_depth=7,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=3,
            gamma=0.05,
            reg_alpha=0.05,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1,
            verbosity=0,
        )
    else:
        print("  [WARN] XGBoost not available — only Linear Regression and Random Forest will be trained.")

    return models


# 6. TRAIN + SAVE

def train_all(X_train, X_test, y_train, y_test):
    scaler   = RobustScaler()
    Xs_train = scaler.fit_transform(X_train)
    Xs_test  = scaler.transform(X_test)

    results = {}
    models  = get_models()

    for name, model in models.items():
        print(f"  Training {name}...", end=' ', flush=True)
        # Linear Regression uses scaled features; tree models use raw values
        Xt = Xs_train if name in LINEAR_MODELS else X_train.values
        Xv = Xs_test  if name in LINEAR_MODELS else X_test.values

        model.fit(Xt, y_train)
        preds = np.clip(model.predict(Xv), 0, None)

        rmse = round(float(np.sqrt(mean_squared_error(y_test, preds))), 4)
        mae  = round(float(mean_absolute_error(y_test, preds)), 4)
        r2   = round(float(r2_score(y_test, preds)), 4)

        results[name] = {'rmse': rmse, 'mae': mae, 'r2': r2}
        print(f"RMSE={rmse:.1f}  R²={r2:.4f}")

        safe_name = name.replace(' ', '_')
        with open(os.path.join(MODELS_DIR, f'{safe_name}.pkl'), 'wb') as f:
            pickle.dump(model, f)

    with open(os.path.join(MODELS_DIR, 'scaler.pkl'), 'wb') as f:
        pickle.dump(scaler, f)

    return results, scaler


# 7. MAIN

if __name__ == '__main__':
    print("=" * 60)
    print("  BigMart Sales Forecasting — ML Pipeline v4 (Trimmed)")
    xgb_str = "XGBoost ✓" if HAS_XGB else "XGBoost ✗ (pip install xgboost)"
    print(f"  Models: Linear Regression | Random Forest | {xgb_str}")
    print("=" * 60)

    # Clear and re-fit encoders fresh each run
    LABEL_ENCODERS.clear()

    # Suggest running the generator if DataSet.csv is small (original BigMart)
    train_rows = sum(1 for _ in open(DATA_PATH)) - 1
    if train_rows < 9000:
        print(f"\n  ⚠  DataSet.csv has only {train_rows:,} rows (original BigMart).")
        print("     For higher accuracy (R²≈0.87+), run first:")
        print("         python generate_dataset.py")
        print("     Continuing with current dataset...\n")
    else:
        print(f"\n  ✓  Enriched dataset detected ({train_rows:,} rows).\n")

    train_df, test_df = load_data()
    run_eda(train_df)

    print("\n  Preprocessing + Feature Engineering...")
    train_clean, wmap, vmap, smap = preprocess(train_df, is_train=True)
    test_clean,  _,    _,    _   = preprocess(test_df,
                                               item_weight_map=wmap,
                                               vis_mean_map=vmap,
                                               size_mode_map=smap,
                                               is_train=False)

    train_enc = encode(train_clean, fit=True)
    encode(test_clean, fit=False)

    X = train_enc[FEATURE_COLS]
    y = train_enc['Item_Outlet_Sales']

    X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"  Train: {X_tr.shape}  |  Val: {X_val.shape}")
    print(f"  Features: {len(FEATURE_COLS)}")

    print("\n── Training Models ──")
    results, _ = train_all(X_tr, X_val, y_tr, y_val)

    best_name = max(results, key=lambda k: results[k]['r2'])
    best      = results[best_name]
    print(f"\n🏆 Best: {best_name}  R²={best['r2']}  RMSE={best['rmse']}")

    meta = {
        'best_model':     best_name,
        'feature_cols':   FEATURE_COLS,
        'cat_cols':       CAT_COLS,
        'model_results':  results,
        'label_encoders': {k: list(v.classes_) for k, v in LABEL_ENCODERS.items()},
        'preprocessing':  {'item_weight_map': wmap,
                           'vis_mean_map':    vmap,
                           'size_mode_map':   smap},
    }
    with open(os.path.join(MODELS_DIR, 'metadata.json'), 'w') as f:
        json.dump(meta, f, indent=2, default=str)
    with open(os.path.join(MODELS_DIR, 'label_encoders.pkl'), 'wb') as f:
        pickle.dump(LABEL_ENCODERS, f)

    print("\n✓ All models saved to:", MODELS_DIR)
    print("\n── Final Leaderboard ──")
    for name, m in sorted(results.items(), key=lambda x: -x[1]['r2']):
        marker = "  🏆" if name == best_name else ""
        print(f"  {name:<25}  R²={m['r2']:.4f}  RMSE={m['rmse']:.1f}{marker}")