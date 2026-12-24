# predictor/views.py

from django.shortcuts import render
from django.http import HttpResponseRedirect
from datetime import datetime

from .predictor_utils import (
    predict_atp_winner_with_confidence,
    predict_wta_winner_with_confidence,
)
from .models import PredictionRequest


def home(request):
    recent = PredictionRequest.objects.order_by('-request_time')[:8]
    return render(request, 'predictor/home.html', {'recent_predictions': recent})


def predict_view(request):
    if request.method != 'POST':
        return HttpResponseRedirect('/')

    tour_category  = request.POST.get('tour_category')
    player_1       = request.POST.get('player_1')
    player_2       = request.POST.get('player_2')
    player_1_rank  = int(request.POST.get('player_1_rank'))
    player_2_rank  = int(request.POST.get('player_2_rank'))
    surface        = request.POST.get('surface')
    tourney_date   = datetime.strptime(request.POST.get('tourney_date'), '%Y-%m-%d').date()

    odd1    = float(request.POST.get('odd_1'))
    odd2    = float(request.POST.get('odd_2'))
    pts1    = float(request.POST.get('pts_1'))
    pts2    = float(request.POST.get('pts_2'))
    best_of = int(request.POST.get('best_of'))

    series_str     = request.POST.get('series', '') if tour_category == 'ATP' else ''
    tournament_str = request.POST.get('tournament')
    round_str      = request.POST.get('round')

    if tour_category == 'ATP':
        flag, confidence, model_type = predict_atp_winner_with_confidence(
            player_1=player_1,
            player_2=player_2,
            surface=surface,
            tourney_date=tourney_date,
            tournament=tournament_str,
            round_name=round_str,
            player_1_rank=player_1_rank,
            player_2_rank=player_2_rank,
            odd1=odd1,
            odd2=odd2,
            pts1=pts1,
            pts2=pts2,
            best_of=best_of,
            series=series_str,
        )
    else:
        flag, confidence, model_type = predict_wta_winner_with_confidence(
            player_1=player_1,
            player_2=player_2,
            surface=surface,
            tourney_date=tourney_date,
            tournament=tournament_str,
            round_name=round_str,
            player_1_rank=player_1_rank,
            player_2_rank=player_2_rank,
            odd1=odd1,
            odd2=odd2,
            pts1=pts1,
            pts2=pts2,
            best_of=best_of,
        )

    predicted_winner = player_1 if flag == 1 else player_2

    PredictionRequest(
        player_1        = player_1,
        player_2        = player_2,
        player_1_rank   = player_1_rank,
        player_2_rank   = player_2_rank,
        surface         = surface,
        tourney_date    = tourney_date,
        tour_category   = tour_category,
        predicted_winner= predicted_winner,
        confidence      = confidence,
        model_type      = model_type,
    ).save()

    confidence_pct    = int(confidence)
    p2_confidence_pct = 100 - confidence_pct

    context = {
        'tour_category':         tour_category,
        'player_1':              player_1,
        'player_2':              player_2,
        'player_1_rank':         player_1_rank,
        'player_2_rank':         player_2_rank,
        'surface':               surface,
        'tourney_date':          tourney_date,
        'odd_1':                 odd1,
        'odd_2':                 odd2,
        'pts_1':                 pts1,
        'pts_2':                 pts2,
        'best_of':               best_of,
        'series':                series_str,
        'tournament':            tournament_str,
        'round':                 round_str,
        'predicted_winner':      predicted_winner,
        'confidence':            confidence_pct / 100.0,
        'model_type':            model_type,
        'confidence_percent':    confidence_pct,
        'p2_confidence_percent': p2_confidence_pct,
    }

    if getattr(request, 'htmx', False):
        return render(request, 'predictor/partials/result_card.html', context)
    return render(request, 'predictor/result.html', context)
