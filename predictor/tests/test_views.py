# predictor/tests/test_views.py
"""
Offline tests for web views, form validation (B2), and confidence alignment (B6).
"""

from unittest.mock import patch

from django.test import Client, TestCase
from django.urls import reverse

from predictor.models import PredictionRequest


def _valid_payload(**overrides):
    data = {
        'tour_category': 'ATP',
        'surface': 'Clay',
        'best_of': '5',
        'player_1': 'Djokovic N.',
        'player_2': 'Nadal R.',
        'player_1_rank': '1',
        'player_2_rank': '2',
        'pts_1': '9000',
        'pts_2': '8500',
        'odd_1': '1.50',
        'odd_2': '2.60',
        'tourney_date': '2025-06-01',
        'tournament': 'French Open',
        'round': 'The Final',
        'series': 'Grand Slam',
    }
    data.update(overrides)
    return data


class TestHomeView(TestCase):
    def test_home_renders_200_with_valid_form_action_and_htmx(self):
        resp = Client().get(reverse('home'))
        self.assertEqual(resp.status_code, 200)
        html = resp.content.decode('utf-8')
        predict_url = reverse('predict')
        self.assertIn(f'action="{predict_url}"', html)
        self.assertIn(f'hx-post="{predict_url}"', html)
        self.assertIn('method="post"', html)
        self.assertIn('htmx:beforeSwap', html)


class TestPredictValidation(TestCase):
    def test_get_predict_redirects_home(self):
        resp = Client().get(reverse('predict'))
        self.assertEqual(resp.status_code, 302)
        self.assertEqual(resp['Location'], '/')

    @patch('predictor.views.predict_atp_winner_with_confidence')
    def test_invalid_inputs_return_400_without_predict_or_db_write(self, mock_pred):
        bad_cases = [
            _valid_payload(odd_1='0.50'),
            _valid_payload(player_1_rank='0'),
            _valid_payload(player_1='Djokovic N.', player_2='djokovic n.'),
            _valid_payload(tourney_date='06/01/2025'),
            _valid_payload(player_1=''),
        ]
        client = Client()
        for payload in bad_cases:
            resp = client.post(reverse('predict'), payload, HTTP_HX_REQUEST='true')
            self.assertEqual(resp.status_code, 400)
            self.assertIn('Prediction failed', resp.content.decode('utf-8'))
            self.assertNotIn('<html', resp.content.decode('utf-8').lower())

        # Also check non-HTMX 400 renders full page
        resp_full = client.post(reverse('predict'), _valid_payload(odd_2='1.00'))
        self.assertEqual(resp_full.status_code, 400)
        self.assertIn('<html', resp_full.content.decode('utf-8').lower())

        mock_pred.assert_not_called()
        self.assertEqual(PredictionRequest.objects.count(), 0)


class TestPredictConfidenceAlignment(TestCase):
    @patch('predictor.views.predict_atp_winner_with_confidence', return_value=(1, 78.4, 'Enhanced'))
    def test_p1_win_bar_and_badge(self, mock_atp):
        resp = Client().post(reverse('predict'), _valid_payload(), HTTP_HX_REQUEST='true')
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.context['p1_confidence_percent'], 78)
        self.assertEqual(resp.context['p2_confidence_percent'], 22)
        self.assertEqual(resp.context['winner_confidence_percent'], 78)
        self.assertEqual(resp.context['confidence_percent'], 78)
        self.assertAlmostEqual(resp.context['confidence'], 0.78)
        html = resp.content.decode('utf-8')
        self.assertIn('style="width: 78%"', html)
        self.assertIn('78%', html)
        self.assertIn('22%', html)
        self.assertIn('High confidence', html)
        self.assertEqual(PredictionRequest.objects.get().predicted_winner, 'Djokovic N.')

    @patch('predictor.views.predict_atp_winner_with_confidence', return_value=(0, 82.0, 'Enhanced'))
    def test_p2_win_flips_bar_to_p1_share_and_keeps_winner_badge(self, mock_atp):
        resp = Client().post(reverse('predict'), _valid_payload(), HTTP_HX_REQUEST='true')
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.context['p1_confidence_percent'], 18)
        self.assertEqual(resp.context['p2_confidence_percent'], 82)
        self.assertEqual(resp.context['winner_confidence_percent'], 82)
        html = resp.content.decode('utf-8')
        self.assertIn('style="width: 18%"', html)
        self.assertIn('18%', html)
        self.assertIn('82%', html)
        self.assertIn('High confidence', html)
        self.assertNotIn('Low confidence', html)
        self.assertEqual(PredictionRequest.objects.get().predicted_winner, 'Nadal R.')

    @patch('predictor.views.predict_wta_winner_with_confidence', return_value=(0, 64.6, 'Enhanced'))
    def test_wta_route_and_moderate_badge(self, mock_wta):
        payload = _valid_payload(
            tour_category='WTA', player_1='Swiatek I.', player_2='Sabalenka A.', best_of='3'
        )
        resp = Client().post(reverse('predict'), payload, HTTP_HX_REQUEST='true')
        self.assertEqual(resp.status_code, 200)
        mock_wta.assert_called_once()
        self.assertEqual(resp.context['p1_confidence_percent'], 35)
        self.assertEqual(resp.context['p2_confidence_percent'], 65)
        self.assertEqual(resp.context['winner_confidence_percent'], 65)
        self.assertIn('Moderate confidence', resp.content.decode('utf-8'))
