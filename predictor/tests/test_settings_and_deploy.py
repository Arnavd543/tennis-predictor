# predictor/tests/test_settings_and_deploy.py
"""
Offline tests for fail-closed settings (B3), App Runner deploy workflow (B3), and Dockerfile (B4).
"""

import os
import subprocess
import sys

from django.conf import settings
from django.test import TestCase


_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _eval_settings(env_overrides):
    """Import tennis_predictor.settings in a clean subprocess without .env interference."""
    env = {
        'PATH': os.environ.get('PATH', ''),
        'PYTHONPATH': _REPO_ROOT,
    }
    env.update(env_overrides)
    code = (
        "import dotenv; dotenv.load_dotenv = lambda *a, **k: None; "
        "import json, tennis_predictor.settings as s; "
        "print(json.dumps({"
        "'DEBUG': s.DEBUG, "
        "'SECRET_KEY': s.SECRET_KEY, "
        "'ALLOWED_HOSTS': s.ALLOWED_HOSTS, "
        "'CSRF_TRUSTED_ORIGINS': getattr(s, 'CSRF_TRUSTED_ORIGINS', None)"
        "}))"
    )
    return subprocess.run(
        [sys.executable, '-c', code],
        cwd=_REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
    )


class TestProductionSettings(TestCase):
    def test_prod_empty_secret_key_raises_improperly_configured(self):
        res = _eval_settings({'DEBUG': 'False'})
        self.assertNotEqual(res.returncode, 0)
        self.assertIn('ImproperlyConfigured', res.stderr)

    def test_prod_django_insecure_secret_key_raises_improperly_configured(self):
        res = _eval_settings({
            'DEBUG': 'False',
            'SECRET_KEY': 'django-insecure-not-allowed-in-prod',
        })
        self.assertNotEqual(res.returncode, 0)
        self.assertIn('ImproperlyConfigured', res.stderr)

    def test_prod_valid_secret_key_filters_blank_hosts_and_origins(self):
        res = _eval_settings({
            'DEBUG': 'False',
            'SECRET_KEY': 'valid-prod-secret-key-0123456789',
            'ALLOWED_HOSTS': 'example.com, , www.example.com, ',
            'CSRF_TRUSTED_ORIGINS': ' , https://example.com , ',
        })
        self.assertEqual(res.returncode, 0, res.stderr)
        import json
        data = json.loads(res.stdout)
        self.assertFalse(data['DEBUG'])
        self.assertEqual(data['ALLOWED_HOSTS'], ['example.com', 'www.example.com'])
        self.assertEqual(data['CSRF_TRUSTED_ORIGINS'], ['https://example.com'])

    def test_dev_mode_allows_empty_secret_key(self):
        res = _eval_settings({'DEBUG': 'True'})
        self.assertEqual(res.returncode, 0, res.stderr)
        import json
        data = json.loads(res.stdout)
        self.assertTrue(data['DEBUG'])
        self.assertTrue(data['SECRET_KEY'].startswith('django-insecure-'))


class TestDeployAndDockerfile(TestCase):
    def test_deploy_workflow_patches_image_only_and_quotes_arn(self):
        path = os.path.join(_REPO_ROOT, '.github', 'workflows', 'deploy.yml')
        with open(path, 'r', encoding='utf-8') as f:
            content = f.read()
        self.assertIn('aws apprunner describe-service', content)
        self.assertIn('jq -e', content)
        self.assertIn('.ImageRepository.ImageIdentifier = $image', content)
        self.assertIn('--source-configuration "$UPDATED_SOURCE_CONFIG"', content)
        self.assertIn('--service-arn "${{ secrets.APP_RUNNER_ARN }}"', content)

    def test_dockerfile_collectstatic_sets_build_secret_key(self):
        path = os.path.join(_REPO_ROOT, 'Dockerfile')
        with open(path, 'r', encoding='utf-8') as f:
            content = f.read()
        self.assertIn(
            'RUN SECRET_KEY=build-only-collectstatic-placeholder python manage.py collectstatic --noinput',
            content,
        )
