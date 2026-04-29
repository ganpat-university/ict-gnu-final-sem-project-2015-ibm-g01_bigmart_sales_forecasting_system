from django.db import models
from django.contrib.auth.models import User


class SalesRecord(models.Model):
    """Every row from DataSet.csv — stored in SQLite."""
    item_identifier           = models.CharField(max_length=20, db_index=True)
    item_weight               = models.FloatField(null=True, blank=True)
    item_fat_content          = models.CharField(max_length=50)
    item_visibility           = models.FloatField()
    item_type                 = models.CharField(max_length=100, db_index=True)
    item_mrp                  = models.FloatField()
    outlet_identifier         = models.CharField(max_length=20, db_index=True)
    outlet_establishment_year = models.IntegerField()
    outlet_size               = models.CharField(max_length=50, null=True, blank=True)
    outlet_location_type      = models.CharField(max_length=50)
    outlet_type               = models.CharField(max_length=100)
    item_outlet_sales         = models.FloatField()

    class Meta:
        ordering = ['-item_outlet_sales']
        verbose_name = 'Sales Record'
        verbose_name_plural = 'Sales Records'

    def __str__(self):
        return f"{self.item_identifier} @ {self.outlet_identifier} — ₹{self.item_outlet_sales:.0f}"


class PredictionLog(models.Model):
    """Every prediction made via the UI — logged with user info."""
    user                      = models.ForeignKey(User, on_delete=models.SET_NULL, null=True, blank=True)
    created_at                = models.DateTimeField(auto_now_add=True)
    item_identifier           = models.CharField(max_length=20, blank=True)
    item_weight               = models.FloatField()
    item_fat_content          = models.CharField(max_length=50)
    item_visibility           = models.FloatField()
    item_type                 = models.CharField(max_length=100)
    item_mrp                  = models.FloatField()
    outlet_identifier         = models.CharField(max_length=20)
    outlet_establishment_year = models.IntegerField()
    outlet_size               = models.CharField(max_length=50)
    outlet_location_type      = models.CharField(max_length=50)
    outlet_type               = models.CharField(max_length=100)
    model_used                = models.CharField(max_length=100)
    predicted_sales           = models.FloatField()

    class Meta:
        ordering = ['-created_at']
        verbose_name = 'Prediction Log'

    def __str__(self):
        return f"₹{self.predicted_sales:.0f} on {self.created_at:%d %b %Y %H:%M} by {self.user}"


class StoreProfile(models.Model):
    """Derived per-store statistics — refreshed when dataset is loaded."""
    outlet_identifier         = models.CharField(max_length=20, unique=True)
    outlet_type               = models.CharField(max_length=100)
    outlet_size               = models.CharField(max_length=50)
    outlet_location_type      = models.CharField(max_length=50)
    establishment_year        = models.IntegerField()
    total_sales               = models.FloatField(default=0)
    avg_sales                 = models.FloatField(default=0)
    max_sales                 = models.FloatField(default=0)
    min_sales                 = models.FloatField(default=0)
    num_records               = models.IntegerField(default=0)
    updated_at                = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ['-total_sales']

    def __str__(self):
        return f"{self.outlet_identifier} ({self.outlet_type})"
