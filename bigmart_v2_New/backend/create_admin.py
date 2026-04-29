"""
Standalone script — creates the admin superuser.
Run from inside backend/ folder:  python create_admin.py
"""
import os
import sys
import django

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'bigmart.settings')
django.setup()

from django.contrib.auth.models import User

if User.objects.filter(username='admin').exists():
    print('[SKIP] Admin user already exists.')
else:
    User.objects.create_superuser(
        username='admin',
        email='admin@bigmart.com',
        password='admin123'
    )
    print('[OK] Admin user created.')
    print('     Username : admin')
    print('     Password : admin123')