# predictor/views.py

from django.shortcuts import render
from django.http import HttpResponseRedirect

from .forms import PredictionInputForm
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

    form = PredictionInputForm(request.POST)
    if not form.is_valid():
        errors = []
        for field, errs in form.errors.items():
            if field == '__all__':
                errors.extend(errs)
            else:
                errors.append(f"{field}: {', '.join(errs)}")
        error_msg = "; ".join(errors) if errors else "Invalid prediction input."
        context = {'error': error_msg, 'form_errors': form.errors}
        template = (
            'predictor/partials/result_card.html'
            if request.headers.get('HX-Request') == 'true'
            else 'predictor/result.html'
        )
        return render(request, template, context, status=400)

    data = form.cleaned_data
    tour_category  = data['tour_category']
    player_1       = data['player_1']
    player_2       = data['player_2']
    player_1_rank  = data['player_1_rank']
    player_2_rank  = data['player_2_rank']
    surface        = data['surface']
    tourney_date   = data['tourney_date']

    odd1    = data['odd_1']
    odd2    = data['odd_2']
    pts1    = data['pts_1']
    pts2    = data['pts_2']
    best_of = data['best_of']

    series_str     = data.get('series', '') if tour_category == 'ATP' else ''
    tournament_str = data['tournament']
    round_str      = data['round']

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

    winner_confidence_pct = int(round(confidence))
    p1_confidence_pct     = winner_confidence_pct if flag == 1 else 100 - winner_confidence_pct
    p2_confidence_pct     = 100 - p1_confidence_pct

    context = {
        'tour_category':             tour_category,
        'player_1':                  player_1,
        'player_2':                  player_2,
        'player_1_rank':             player_1_rank,
        'player_2_rank':             player_2_rank,
        'surface':                   surface,
        'tourney_date':              tourney_date,
        'odd_1':                     odd1,
        'odd_2':                     odd2,
        'pts_1':                     pts1,
        'pts_2':                     pts2,
        'best_of':                   best_of,
        'series':                    series_str,
        'tournament':                tournament_str,
        'round':                     round_str,
        'predicted_winner':          predicted_winner,
        'confidence':                winner_confidence_pct / 100.0,
        'model_type':                model_type,
        'confidence_percent':        winner_confidence_pct,
        'winner_confidence_percent': winner_confidence_pct,
        'p1_confidence_percent':     p1_confidence_pct,
        'p2_confidence_percent':     p2_confidence_pct,
    }

    if request.headers.get('HX-Request') == 'true':
        return render(request, 'predictor/partials/result_card.html', context)
    return render(request, 'predictor/result.html', context)
