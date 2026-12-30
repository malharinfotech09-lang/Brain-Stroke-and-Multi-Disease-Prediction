from django.contrib import admin
from django.contrib.auth import views as auth_views
from django.urls import path
from diagnosis import views

urlpatterns = [
    path("admin/", admin.site.urls),
    path("", views.dashboard, name="dashboard"),
    path("register/", views.register, name="register"),
    path("login/", auth_views.LoginView.as_view(template_name="diagnosis/login.html"), name="login"),
    path("logout/", auth_views.LogoutView.as_view(), name="logout"),
    path("image/", views.image_analysis, name="image_analysis"),
    path("text/", views.text_analysis, name="text_analysis"),
]
