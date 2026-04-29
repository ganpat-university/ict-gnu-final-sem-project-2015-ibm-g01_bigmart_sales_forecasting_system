"""
Standalone script — loads DataSet.csv into SQLite.
Called by setup.bat:  python load_data.py <path_to_ml_folder>
"""
import os, sys, django
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'bigmart.settings')
django.setup()

from pathlib import Path
from sales.models import SalesRecord, StoreProfile

if SalesRecord.objects.exists():
    print(f'[SKIP] Already loaded: {SalesRecord.objects.count()} records, {StoreProfile.objects.count()} stores.')
    sys.exit(0)

ml_dir   = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / 'ml'
csv_path = ml_dir / 'DataSet.csv'

if not csv_path.exists():
    print(f'[ERROR] DataSet.csv not found at: {csv_path}')
    sys.exit(1)

import pandas as pd
print(f'Loading {csv_path} ...')
df = pd.read_csv(csv_path)
df['Outlet_Size'] = df['Outlet_Size'].fillna('Medium')
df['Item_Weight']  = df['Item_Weight'].fillna(df['Item_Weight'].median())

SalesRecord.objects.bulk_create([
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
], batch_size=500)

agg    = df.groupby('Outlet_Identifier').agg(total_sales=('Item_Outlet_Sales','sum'),avg_sales=('Item_Outlet_Sales','mean'),max_sales=('Item_Outlet_Sales','max'),min_sales=('Item_Outlet_Sales','min'),num_records=('Item_Outlet_Sales','count')).reset_index()
info   = df[['Outlet_Identifier','Outlet_Type','Outlet_Size','Outlet_Location_Type','Outlet_Establishment_Year']].drop_duplicates('Outlet_Identifier')
merged = agg.merge(info, on='Outlet_Identifier')

StoreProfile.objects.all().delete()
StoreProfile.objects.bulk_create([
    StoreProfile(outlet_identifier=r['Outlet_Identifier'],outlet_type=r['Outlet_Type'],outlet_size=str(r['Outlet_Size']),outlet_location_type=r['Outlet_Location_Type'],establishment_year=int(r['Outlet_Establishment_Year']),total_sales=float(r['total_sales']),avg_sales=float(r['avg_sales']),max_sales=float(r['max_sales']),min_sales=float(r['min_sales']),num_records=int(r['num_records']))
    for _, r in merged.iterrows()
])

print(f'[OK] Loaded {SalesRecord.objects.count()} sales records and {StoreProfile.objects.count()} stores into SQLite.')