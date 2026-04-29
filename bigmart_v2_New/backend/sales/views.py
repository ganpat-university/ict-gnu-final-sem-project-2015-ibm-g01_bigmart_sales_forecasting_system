import json
import os
import base64
from pathlib import Path

from django.shortcuts import render, redirect
from django.contrib.auth import authenticate, login
from django.contrib.auth.models import User
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from django.conf import settings
from django.http import JsonResponse
from django.db.models import Avg, Sum, Count, Max, Min
from django.views.decorators.csrf import csrf_exempt

from .models import SalesRecord, PredictionLog, StoreProfile


def safe_count(model):
    try:
        return model.objects.count()
    except Exception:
        return 0


def safe_json(data, status=200):
    return JsonResponse(data, status=status, safe=False)


def _get_ml():
    try:
        from .ml_engine import predict, available_models, get_model_results, get_best_model_name
        return predict, available_models, get_model_results, get_best_model_name
    except Exception:
        return None, None, None, None


# ── AUTH ──────────────────────────────────────────────────────
def landing(request):
    if request.user.is_authenticated:
        return redirect('dashboard')
    return render(request, 'sales/landing.html')


def login_view(request):
    if request.user.is_authenticated:
        return redirect('dashboard')
    if request.method == 'POST':
        username = request.POST.get('username', '').strip()
        password = request.POST.get('password', '')
        user = authenticate(request, username=username, password=password)
        if user:
            login(request, user)
            return redirect('dashboard')
        messages.error(request, 'Invalid username or password.')
    return render(request, 'sales/login.html')


def register_view(request):
    if request.user.is_authenticated:
        return redirect('dashboard')
    if request.method == 'POST':
        username  = request.POST.get('username', '').strip()
        email     = request.POST.get('email', '').strip()
        password  = request.POST.get('password', '')
        password2 = request.POST.get('password2', '')
        if password != password2:
            messages.error(request, 'Passwords do not match.')
        elif User.objects.filter(username=username).exists():
            messages.error(request, 'Username already taken.')
        elif len(password) < 6:
            messages.error(request, 'Password must be at least 6 characters.')
        else:
            user = User.objects.create_user(username=username, email=email, password=password)
            login(request, user)
            return redirect('dashboard')
    return render(request, 'sales/register.html')


# ── DASHBOARD PAGES ───────────────────────────────────────────
@login_required
def dashboard(request):
    ctx = {
        'total_records': safe_count(SalesRecord),
        'total_stores':  safe_count(StoreProfile),
        'user': request.user,
    }
    return render(request, 'sales/dashboard.html', ctx)


@login_required
def predict_page(request):
    _, avail, _, best = _get_ml()
    
    # Get unique item identifiers for autocomplete
    try:
        item_ids = list(SalesRecord.objects.values_list('item_identifier', flat=True).distinct().order_by('item_identifier'))
    except Exception:
        item_ids = []

    ctx = {
        'models': avail() if avail else ['Extra_Trees', 'Random_Forest', 'Gradient_Boosting'],
        'best_model': (best().replace(' ', '_') if best else 'Extra_Trees'),
        'item_ids': item_ids,
        'item_types': [
            'Fruits and Vegetables', 'Snack Foods', 'Household', 'Frozen Foods',
            'Dairy', 'Canned', 'Baking Goods', 'Health and Hygiene',
            'Soft Drinks', 'Meat', 'Breads', 'Hard Drinks',
            'Others', 'Starchy Foods', 'Breakfast', 'Seafood',
        ],
        'outlets': ['OUT049','OUT018','OUT010','OUT013','OUT027',
                    'OUT045','OUT017','OUT046','OUT035','OUT019'],
    }
    return render(request, 'sales/predict.html', ctx)


@login_required
def stores_page(request):
    try:
        stores = list(StoreProfile.objects.all().values())
    except Exception:
        stores = []
    return render(request, 'sales/stores.html', {'stores': stores})


@login_required
def models_page(request):
    _, _, get_results, _ = _get_ml()
    results = get_results() if get_results else {}
    return render(request, 'sales/models.html', {
        'results': json.dumps(results),
        'results_count': len(results),
    })


@login_required
def analysis_page(request):
    import json as _json
    plots_dir = Path(settings.ML_EDA_PLOTS)
    plots = sorted([p.stem for p in plots_dir.glob('*.png')]) if plots_dir.exists() else []
    return render(request, 'sales/analysis.html', {
        'plots': plots,
        'plots_json': _json.dumps(plots),
    })


@login_required
def history_page(request):
    try:
        logs = PredictionLog.objects.filter(user=request.user).order_by('-created_at')[:100]
    except Exception:
        logs = []
    return render(request, 'sales/history.html', {'logs': logs})


# ── API ───────────────────────────────────────────────────────
def api_eda_stats(request):
    sf = Path(settings.ML_EDA_STATS)
    if not sf.exists():
        return safe_json({'error': 'Run train_models.py first.'}, 404)
    with open(sf) as f:
        data = json.load(f)
    data['db_records'] = safe_count(SalesRecord)
    return safe_json(data)


def api_eda_plot(request, plot_name):
    path = Path(settings.ML_EDA_PLOTS) / f'{plot_name}.png'
    if not path.exists():
        return safe_json({'error': 'Plot not found'}, 404)
    with open(path, 'rb') as f:
        img = base64.b64encode(f.read()).decode()
    return safe_json({'image': img, 'name': plot_name})


def api_list_plots(request):
    d = Path(settings.ML_EDA_PLOTS)
    plots = sorted([p.stem for p in d.glob('*.png')]) if d.exists() else []
    return safe_json({'plots': plots})


def api_model_performance(request):
    _, avail, get_results, best = _get_ml()
    results = get_results() if get_results else {}
    return safe_json({
        'results': results,
        'available': avail() if avail else [],
        'best': best() if best else 'N/A',
    })


@csrf_exempt
def api_predict(request):
    if request.method != 'POST':
        return safe_json({'error': 'POST only'}, 405)
    try:
        data = json.loads(request.body)
    except Exception:
        return safe_json({'error': 'Invalid JSON'}, 400)

    required = ['item_weight','item_fat_content','item_visibility','item_type',
                'item_mrp','outlet_identifier','outlet_establishment_year',
                'outlet_size','outlet_location_type','outlet_type']
    missing = [f for f in required if f not in data]
    if missing:
        return safe_json({'error': f'Missing: {missing}'}, 400)

    predict_fn, _, _, _ = _get_ml()
    if not predict_fn:
        return safe_json({'error': 'ML models not loaded. Run train_models.py first.'}, 503)

    try:
        result = predict_fn(data, model_name=data.get('model_name'))
    except Exception as e:
        return safe_json({'error': str(e)}, 500)

    user = request.user if request.user.is_authenticated else None
    try:
        PredictionLog.objects.create(
            user=user,
            item_identifier=data.get('item_identifier', ''),
            item_weight=float(data['item_weight']),
            item_fat_content=data['item_fat_content'],
            item_visibility=float(data['item_visibility']),
            item_type=data['item_type'],
            item_mrp=float(data['item_mrp']),
            outlet_identifier=data['outlet_identifier'],
            outlet_establishment_year=int(data['outlet_establishment_year']),
            outlet_size=data['outlet_size'],
            outlet_location_type=data['outlet_location_type'],
            outlet_type=data['outlet_type'],
            model_used=result['model_used'],
            predicted_sales=result['predicted_sales'],
        )
    except Exception:
        pass

    return safe_json(result)


def api_prediction_history(request):
    try:
        qs = PredictionLog.objects.filter(user=request.user) \
            if request.user.is_authenticated else PredictionLog.objects.all()
        logs = list(qs.order_by('-created_at')[:50].values(
            'id','created_at','item_identifier','item_type','item_mrp',
            'outlet_identifier','outlet_type','model_used','predicted_sales'))
        for lg in logs:
            if lg['created_at']:
                lg['created_at'] = lg['created_at'].strftime('%d %b %Y, %H:%M')
    except Exception:
        logs = []
    return safe_json({'predictions': logs})


def api_store_analytics(request):
    try:
        stores = list(StoreProfile.objects.all().order_by('-total_sales').values())
    except Exception:
        stores = []
    return safe_json({'stores': stores})


def api_item_analytics(request):
    try:
        items = list(SalesRecord.objects.values('item_type').annotate(
            avg_sales=Avg('item_outlet_sales'),
            total_sales=Sum('item_outlet_sales'),
            num_records=Count('id'),
        ).order_by('-avg_sales'))
    except Exception:
        items = []
    return safe_json({'item_types': items})


@csrf_exempt
def api_load_dataset(request):
    if request.method != 'POST':
        return safe_json({'error': 'POST only'}, 405)

    import pandas as pd

    csv_path = Path(settings.ML_DIR) / 'DataSet.csv'
    if not csv_path.exists():
        return safe_json({'error': f'DataSet.csv not found at: {csv_path}'}, 404)

    if SalesRecord.objects.exists():
        return safe_json({'message': 'Already loaded',
                          'records': SalesRecord.objects.count(),
                          'stores': StoreProfile.objects.count()})

    try:
        df = pd.read_csv(csv_path)
        df['Outlet_Size'] = df['Outlet_Size'].fillna('Medium')
        df['Item_Weight']  = df['Item_Weight'].fillna(df['Item_Weight'].median())

        records = [
            SalesRecord(
                item_identifier=r['Item_Identifier'],
                item_weight=float(r['Item_Weight']),
                item_fat_content=r['Item_Fat_Content'],
                item_visibility=float(r['Item_Visibility']),
                item_type=r['Item_Type'],
                item_mrp=float(r['Item_MRP']),
                outlet_identifier=r['Outlet_Identifier'],
                outlet_establishment_year=int(r['Outlet_Establishment_Year']),
                outlet_size=str(r['Outlet_Size']),
                outlet_location_type=r['Outlet_Location_Type'],
                outlet_type=r['Outlet_Type'],
                item_outlet_sales=float(r['Item_Outlet_Sales']),
            ) for _, r in df.iterrows()
        ]
        SalesRecord.objects.bulk_create(records, batch_size=500)

        StoreProfile.objects.all().delete()
        agg = df.groupby('Outlet_Identifier').agg(
            total_sales=('Item_Outlet_Sales','sum'),
            avg_sales=('Item_Outlet_Sales','mean'),
            max_sales=('Item_Outlet_Sales','max'),
            min_sales=('Item_Outlet_Sales','min'),
            num_records=('Item_Outlet_Sales','count'),
        ).reset_index()
        info = df[['Outlet_Identifier','Outlet_Type','Outlet_Size',
                   'Outlet_Location_Type','Outlet_Establishment_Year']].drop_duplicates('Outlet_Identifier')
        merged = agg.merge(info, on='Outlet_Identifier')

        StoreProfile.objects.bulk_create([
            StoreProfile(
                outlet_identifier=r['Outlet_Identifier'],
                outlet_type=r['Outlet_Type'],
                outlet_size=str(r['Outlet_Size']),
                outlet_location_type=r['Outlet_Location_Type'],
                establishment_year=int(r['Outlet_Establishment_Year']),
                total_sales=float(r['total_sales']),
                avg_sales=float(r['avg_sales']),
                max_sales=float(r['max_sales']),
                min_sales=float(r['min_sales']),
                num_records=int(r['num_records']),
            ) for _, r in merged.iterrows()
        ])

        return safe_json({'message': 'Dataset loaded!',
                          'records': SalesRecord.objects.count(),
                          'stores': StoreProfile.objects.count()})
    except Exception as e:
        return safe_json({'error': str(e)}, 500)


def api_dashboard_summary(request):
    _, _, get_results, best_fn = _get_ml()
    results   = get_results() if get_results else {}
    best_name = best_fn() if best_fn else 'N/A'
    best_r2   = results.get(best_name, {}).get('r2', 0)

    summary = {
        'total_records': safe_count(SalesRecord),
        'total_stores': safe_count(StoreProfile),
        'total_predictions': safe_count(PredictionLog),
        'best_model': best_name,
        'best_r2': round(best_r2, 4),
        'avg_sales': 0,
        'max_sales': 0,
        'total_sales': 0,
    }
    try:
        if SalesRecord.objects.exists():
            agg = SalesRecord.objects.aggregate(
                avg_sales=Avg('item_outlet_sales'),
                max_sales=Max('item_outlet_sales'),
                total_sales=Sum('item_outlet_sales'),
            )
            for k, v in agg.items():
                summary[k] = round(v, 2) if v else 0
    except Exception:
        pass
    return safe_json(summary)


def api_item_details(request, item_id):
    """Fetch metadata for a specific item identifier."""
    try:
        # Take the most recent or common properties
        item = SalesRecord.objects.filter(item_identifier=item_id).first()
        if not item:
            return safe_json({'error': 'Item not found'}, 404)
        
        return safe_json({
            'item_weight': item.item_weight,
            'item_fat_content': item.item_fat_content,
            'item_type': item.item_type,
            'item_mrp': item.item_mrp,
        })
    except Exception as e:
        return safe_json({'error': str(e)}, 500)


def api_store_details(request, store_id):
    """Fetch metadata for a specific store identifier."""
    try:
        store = StoreProfile.objects.filter(outlet_identifier=store_id).first()
        if not store:
            # Fallback to SalesRecord if StoreProfile is missing
            item = SalesRecord.objects.filter(outlet_identifier=store_id).first()
            if not item:
                return safe_json({'error': 'Store not found'}, 404)
            return safe_json({
                'outlet_establishment_year': item.outlet_establishment_year,
                'outlet_size': item.outlet_size,
                'outlet_location_type': item.outlet_location_type,
                'outlet_type': item.outlet_type,
            })
        
        return safe_json({
            'outlet_establishment_year': store.establishment_year,
            'outlet_size': store.outlet_size,
            'outlet_location_type': store.outlet_location_type,
            'outlet_type': store.outlet_type,
        })
    except Exception as e:
        return safe_json({'error': str(e)}, 500)


def api_item_type_averages(request, item_type):
    """Fetch average weight and MRP for a specific item type."""
    try:
        from django.db.models import Avg
        stats = SalesRecord.objects.filter(item_type=item_type).aggregate(
            avg_weight=Avg('item_weight'),
            avg_mrp=Avg('item_mrp')
        )
        if not stats['avg_mrp']:
            return safe_json({'error': 'Item type not found'}, 404)
        
        return safe_json({
            'item_weight': round(stats['avg_weight'], 2) if stats['avg_weight'] else 12.8, # Fallback to global avg
            'item_mrp': round(stats['avg_mrp'], 2),
        })
    except Exception as e:
        return safe_json({'error': str(e)}, 500)