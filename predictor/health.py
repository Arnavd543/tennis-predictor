# predictor/health.py
from django.db import connection
from django.http import JsonResponse

from .predictor_utils import get_model_status


def health_check(request):
    """Health check endpoint returning 200 if DB is reachable, 503 otherwise."""
    try:
        with connection.cursor() as cursor:
            cursor.execute("SELECT 1")
        return JsonResponse({'status': 'ok', 'models': get_model_status()}, status=200)
    except Exception as e:
        return JsonResponse({'status': 'error', 'detail': str(e)}, status=503)
