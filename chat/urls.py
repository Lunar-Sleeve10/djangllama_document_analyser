from django.urls import path
from .views import ChatAPIView, ChatInterfaceView, FileUploadView # <-- Make sure FileUploadView is imported

urlpatterns = [
    path('', ChatInterfaceView.as_view(), name='chat-interface'),
    path('chat/', ChatAPIView.as_view(), name='chat-api'),
    path('upload/', FileUploadView.as_view(), name='file-upload'), # <-- This is the line you were missing
]