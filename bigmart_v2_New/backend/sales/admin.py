from django.contrib import admin
from .models import SalesRecord, PredictionLog, StoreProfile

@admin.register(SalesRecord)
class SalesRecordAdmin(admin.ModelAdmin):
    list_display = ('item_identifier','outlet_identifier','item_type','item_outlet_sales')
    list_filter  = ('outlet_type','item_type','outlet_location_type')
    search_fields = ('item_identifier','outlet_identifier')

@admin.register(PredictionLog)
class PredictionLogAdmin(admin.ModelAdmin):
    list_display = ('created_at','user','item_identifier','predicted_sales','model_used')
    list_filter  = ('model_used',)

@admin.register(StoreProfile)
class StoreProfileAdmin(admin.ModelAdmin):
    list_display = ('outlet_identifier','outlet_type','avg_sales','total_sales','num_records')
