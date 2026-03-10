from django.contrib import admin
from django.urls import path
from mlr_app import views  # Ensure this is mlr_app

urlpatterns = [
    path('admin/', admin.site.urls),
    path('', views.predict_any_csv, name='predict_any_csv'),
    path('preview_csv/', views.preview_csv, name='preview_csv'),
]