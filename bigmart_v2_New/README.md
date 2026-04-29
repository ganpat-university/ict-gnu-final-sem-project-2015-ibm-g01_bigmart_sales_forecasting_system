# BigMart Sales Intelligence Platform v2
## Complete Setup Guide — Read This First

---

## WHAT YOU HAVE

This is a **fully working** real-world web application with:
- Landing page with 3D animation
- Login & Register system (users stored in SQLite)
- Protected dashboard (redirects to login if not authenticated)
- Prediction engine calling a real Django API
- 11 trained ML models (best R² = 0.619, Stacking Ensemble)
- SQLite database storing all sales records + prediction history
- Django Admin panel to manage all data

---

## PROJECT STRUCTURE

```
bigmart_v2/
│
├── ml/                          ← Machine Learning
│   ├── train_models.py          ← Run this FIRST
│   ├── DataSet.csv              ← Training data (8523 rows)
│   ├── Test.csv                 ← Test data (no sales column)
│   ├── eda_stats.json           ← Auto-generated after training
│   ├── eda_plots/               ← Auto-generated chart images
│   └── saved_models/            ← Auto-generated .pkl files
│       ├── Stacking_Ensemble.pkl   ← Best model
│       ├── Extra_Trees.pkl
│       ├── Random_Forest.pkl
│       ├── Gradient_Boosting.pkl
│       ├── ... (8 more models)
│       ├── metadata.json
│       ├── label_encoders.pkl
│       └── scaler.pkl
│
└── backend/                     ← Django Web App
    ├── manage.py                ← Django entry point
    ├── requirements.txt         ← Python dependencies
    ├── db.sqlite3               ← SQLite database (created on first run)
    │
    ├── bigmart/                 ← Django project config
    │   ├── settings.py          ← Database, ML paths, installed apps
    │   ├── urls.py              ← All URL routes
    │   └── wsgi.py
    │
    ├── sales/                   ← Main Django app
    │   ├── models.py            ← 3 DB tables: SalesRecord, PredictionLog, StoreProfile
    │   ├── views.py             ← All page + API views
    │   ├── ml_engine.py         ← Loads .pkl files and runs predictions
    │   ├── admin.py             ← Django admin config
    │   └── apps.py
    │
    └── templates/sales/         ← HTML pages
        ├── base.html            ← Shared CSS/JS, sidebar layout
        ├── sidebar.html         ← Left navigation
        ├── landing.html         ← Homepage with 3D Three.js
        ├── login.html           ← Login form
        ├── register.html        ← Registration form
        ├── dashboard.html       ← Main dashboard with charts
        ├── predict.html         ← Prediction form
        ├── stores.html          ← Store analytics
        ├── models.html          ← ML model comparison
        ├── analysis.html        ← EDA plots
        └── history.html         ← Prediction history
```

---

## STEP-BY-STEP SETUP

### Prerequisites
- Python 3.9 or higher
- pip (comes with Python)
- A terminal / command prompt

---

### STEP 1 — Install Python Dependencies

Open terminal, navigate to the project folder:

```bash
cd bigmart_v2/backend
pip install -r requirements.txt
```

If pip install fails for xgboost, install without it:
```bash
pip install django==4.2.9 djangorestframework==3.14.0 django-cors-headers==4.3.1 pandas scikit-learn numpy matplotlib seaborn pillow
```
XGBoost is optional — the other 10 models still work fine.

---

### STEP 2 — Train the ML Models

```bash
cd bigmart_v2/ml
python3 train_models.py
```

**What this does:**
- Reads DataSet.csv (8523 records)
- Cleans missing values (1463 missing weights, 2410 missing sizes)
- Engineers 21 features from the original 11
- Trains 11 ML models
- Saves .pkl files to ml/saved_models/
- Generates 5 EDA chart images to ml/eda_plots/
- Saves EDA stats to ml/eda_stats.json

**Expected output:**
```
Training Stacking Ensemble... RMSE=1017.9  R²=0.6188
🏆 Best: Stacking Ensemble  R²=0.6188  RMSE=1017.9
```

---

### STEP 3 — Set Up the Django Database

```bash
cd bigmart_v2/backend
python3 manage.py migrate
```

This creates `db.sqlite3` with tables:
- `auth_user` — login accounts
- `sales_salesrecord` — all 8523 BigMart rows
- `sales_predictionlog` — every prediction made
- `sales_storeprofile` — per-store statistics

---

### STEP 4 — Create Admin Account

```bash
python3 manage.py createsuperuser
```

Enter username, email, password when prompted.
(Or use the web register page — it's easier)

---

### STEP 5 — Start the Server

```bash
python3 manage.py runserver
```

You'll see:
```
Starting development server at http://127.0.0.1:8000/
```

---

### STEP 6 — Use the Application

Open your browser and go to:

| URL | What you see |
|-----|-------------|
| `http://127.0.0.1:8000/` | Landing page with 3D animation |
| `http://127.0.0.1:8000/register/` | Create your account |
| `http://127.0.0.1:8000/login/` | Sign in |
| `http://127.0.0.1:8000/dashboard/` | Main dashboard |
| `http://127.0.0.1:8000/predict/` | Sales prediction |
| `http://127.0.0.1:8000/stores/` | Store analytics |
| `http://127.0.0.1:8000/models/` | ML model comparison |
| `http://127.0.0.1:8000/analysis/` | EDA charts |
| `http://127.0.0.1:8000/history/` | Your prediction history |
| `http://127.0.0.1:8000/admin/` | Django admin panel |

---

### STEP 7 — Load the Dataset into the Database

After logging in, click **"Load Dataset"** in the dashboard, or:

```bash
curl -X POST http://127.0.0.1:8000/api/load-dataset/ \
  -H "Content-Type: application/json"
```

This loads all 8,523 rows into SQLite and builds StoreProfile records.
The dashboard charts will then show live data from the database.

---

## DATABASE EXPLAINED

The application uses **SQLite** (`backend/db.sqlite3`).

### Tables Created:

**`sales_salesrecord`** — All 8,523 BigMart rows
```
id, item_identifier, item_weight, item_fat_content, item_visibility,
item_type, item_mrp, outlet_identifier, outlet_establishment_year,
outlet_size, outlet_location_type, outlet_type, item_outlet_sales
```

**`sales_predictionlog`** — Every prediction you run
```
id, user_id, created_at, item_identifier, item_weight, item_fat_content,
item_visibility, item_type, item_mrp, outlet_identifier,
outlet_establishment_year, outlet_size, outlet_location_type,
outlet_type, model_used, predicted_sales
```

**`sales_storeprofile`** — Per-store summary stats
```
id, outlet_identifier, outlet_type, outlet_size, outlet_location_type,
establishment_year, total_sales, avg_sales, max_sales, min_sales,
num_records, updated_at
```

**`auth_user`** — Django's built-in user table (login system)

---

## ML MODEL ACCURACY

| Model | R² Score | RMSE | Notes |
|-------|---------|------|-------|
| **Stacking Ensemble** ⭐ | **0.6188** | **1017.9** | RF + ET + GB stacked |
| Extra Trees | 0.6187 | 1018.1 | Very close 2nd |
| Random Forest | 0.6119 | 1027.1 | Strong base |
| Gradient Boosting | 0.5886 | 1057.4 | Good ensemble |
| Bayesian Ridge | 0.5963 | 1047.5 | Best linear |
| Decision Tree | 0.5381 | 1120.4 | Interpretable |

### Why R² ~0.62 and not higher?

The BigMart dataset has **inherent noise** — real-world retail sales depend on:
- Promotions, seasonality (not in dataset)
- Local competition (not in dataset)
- Weather, festivals (not in dataset)

R² of 0.62 means the model explains **62% of variance** — which is excellent for real retail data without external features. With XGBoost and hyperparameter tuning, expect **0.65–0.67**.

---

## API ENDPOINTS (Reference)

| Method | URL | Description |
|--------|-----|-------------|
| POST | `/api/predict/` | Run prediction (returns JSON) |
| GET | `/api/eda/stats/` | All EDA statistics |
| GET | `/api/eda/plot/<name>/` | Base64 plot image |
| GET | `/api/models/` | All model metrics |
| GET | `/api/analytics/stores/` | Store performance data |
| GET | `/api/predict/history/` | Your prediction log |
| POST | `/api/load-dataset/` | Load CSV into SQLite |
| GET | `/api/dashboard-summary/` | KPI summary |

### Example Prediction API Call:
```bash
curl -X POST http://127.0.0.1:8000/api/predict/ \
  -H "Content-Type: application/json" \
  -d '{
    "item_weight": 9.3,
    "item_fat_content": "Low Fat",
    "item_visibility": 0.066,
    "item_type": "Dairy",
    "item_mrp": 249.80,
    "outlet_identifier": "OUT027",
    "outlet_establishment_year": 1985,
    "outlet_size": "Medium",
    "outlet_location_type": "Tier 3",
    "outlet_type": "Supermarket Type3",
    "model_name": "Stacking_Ensemble"
  }'
```

Response:
```json
{"predicted_sales": 5892.14, "model_used": "Stacking Ensemble"}
```

---

## COMMON ERRORS & FIXES

**"No module named django"**
→ Run: `pip install -r requirements.txt`

**"No such table: sales_salesrecord"**
→ Run: `python3 manage.py migrate`

**"saved_models not found"**
→ Run: `python3 ml/train_models.py` first

**Dashboard shows static data, not from database**
→ Click "Load Dataset" button in dashboard, or POST to `/api/load-dataset/`

**Port 8000 already in use**
→ Run: `python3 manage.py runserver 8001`

---

## PRODUCTION DEPLOYMENT

For real deployment:
1. Set `DEBUG = False` in `settings.py`
2. Set a strong random `SECRET_KEY`
3. Set `ALLOWED_HOSTS = ['yourdomain.com']`
4. Switch to PostgreSQL (change `DATABASES` in settings.py)
5. Run `python3 manage.py collectstatic`
6. Use `gunicorn bigmart.wsgi:application` instead of runserver

---

Built with: Django 4.2 · scikit-learn · pandas · Three.js · Chart.js · Cabinet Grotesk font
