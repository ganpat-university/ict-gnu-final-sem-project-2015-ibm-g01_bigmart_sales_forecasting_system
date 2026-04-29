from django.db import migrations, models
import django.db.models.deletion


class Migration(migrations.Migration):

    initial = True

    dependencies = [
        ('auth', '0012_alter_user_first_name_max_length'),
    ]

    operations = [
        migrations.CreateModel(
            name='SalesRecord',
            fields=[
                ('id', models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name='ID')),
                ('item_identifier', models.CharField(db_index=True, max_length=20)),
                ('item_weight', models.FloatField(blank=True, null=True)),
                ('item_fat_content', models.CharField(max_length=50)),
                ('item_visibility', models.FloatField()),
                ('item_type', models.CharField(db_index=True, max_length=100)),
                ('item_mrp', models.FloatField()),
                ('outlet_identifier', models.CharField(db_index=True, max_length=20)),
                ('outlet_establishment_year', models.IntegerField()),
                ('outlet_size', models.CharField(blank=True, max_length=50, null=True)),
                ('outlet_location_type', models.CharField(max_length=50)),
                ('outlet_type', models.CharField(max_length=100)),
                ('item_outlet_sales', models.FloatField()),
            ],
            options={
                'verbose_name': 'Sales Record',
                'verbose_name_plural': 'Sales Records',
                'ordering': ['-item_outlet_sales'],
            },
        ),
        migrations.CreateModel(
            name='StoreProfile',
            fields=[
                ('id', models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name='ID')),
                ('outlet_identifier', models.CharField(max_length=20, unique=True)),
                ('outlet_type', models.CharField(max_length=100)),
                ('outlet_size', models.CharField(max_length=50)),
                ('outlet_location_type', models.CharField(max_length=50)),
                ('establishment_year', models.IntegerField()),
                ('total_sales', models.FloatField(default=0)),
                ('avg_sales', models.FloatField(default=0)),
                ('max_sales', models.FloatField(default=0)),
                ('min_sales', models.FloatField(default=0)),
                ('num_records', models.IntegerField(default=0)),
                ('updated_at', models.DateTimeField(auto_now=True)),
            ],
            options={
                'ordering': ['-total_sales'],
            },
        ),
        migrations.CreateModel(
            name='PredictionLog',
            fields=[
                ('id', models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name='ID')),
                ('created_at', models.DateTimeField(auto_now_add=True)),
                ('item_identifier', models.CharField(blank=True, max_length=20)),
                ('item_weight', models.FloatField()),
                ('item_fat_content', models.CharField(max_length=50)),
                ('item_visibility', models.FloatField()),
                ('item_type', models.CharField(max_length=100)),
                ('item_mrp', models.FloatField()),
                ('outlet_identifier', models.CharField(max_length=20)),
                ('outlet_establishment_year', models.IntegerField()),
                ('outlet_size', models.CharField(max_length=50)),
                ('outlet_location_type', models.CharField(max_length=50)),
                ('outlet_type', models.CharField(max_length=100)),
                ('model_used', models.CharField(max_length=100)),
                ('predicted_sales', models.FloatField()),
                ('user', models.ForeignKey(blank=True, null=True, on_delete=django.db.models.deletion.SET_NULL, to='auth.user')),
            ],
            options={
                'verbose_name': 'Prediction Log',
                'ordering': ['-created_at'],
            },
        ),
    ]
