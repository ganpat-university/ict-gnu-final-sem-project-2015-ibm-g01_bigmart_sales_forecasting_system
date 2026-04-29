from django.contrib import admin
from django.urls import path, include
from django.conf import settings
from django.conf.urls.static import static
from django.contrib.auth import views as auth_views
from sales import views as sales_views

urlpatterns = [
    path('admin/', admin.site.urls),

    # Auth
    path('', sales_views.landing, name='landing'),
    path('login/', sales_views.login_view, name='login'),
    path('logout/', auth_views.LogoutView.as_view(next_page='/login/'), name='logout'),
    path('register/', sales_views.register_view, name='register'),

    # Dashboard pages
    path('dashboard/', sales_views.dashboard, name='dashboard'),
    path('predict/', sales_views.predict_page, name='predict_page'),
    path('stores/', sales_views.stores_page, name='stores_page'),
    path('models/', sales_views.models_page, name='models_page'),
    path('analysis/', sales_views.analysis_page, name='analysis_page'),
    path('history/', sales_views.history_page, name='history_page'),

    # REST API
    path('api/eda/stats/', sales_views.api_eda_stats),
    path('api/eda/plot/<str:plot_name>/', sales_views.api_eda_plot),
    path('api/eda/plots/', sales_views.api_list_plots),
    path('api/predict/', sales_views.api_predict),
    path('api/predict/history/', sales_views.api_prediction_history),
    path('api/analytics/stores/', sales_views.api_store_analytics),
    path('api/analytics/items/', sales_views.api_item_analytics),
    path('api/models/', sales_views.api_model_performance),
    path('api/load-dataset/', sales_views.api_load_dataset),
    path('api/dashboard-summary/', sales_views.api_dashboard_summary),
    path('api/item-details/<str:item_id>/', sales_views.api_item_details),
    path('api/store-details/<str:store_id>/', sales_views.api_store_details),
    path('api/item-type-averages/<str:item_type>/', sales_views.api_item_type_averages),
] + static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)
