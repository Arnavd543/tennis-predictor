# predictor/forms.py

from django import forms


class PredictionInputForm(forms.Form):
    """Validate and coerce match prediction inputs from the web form."""

    tour_category = forms.ChoiceField(choices=[('ATP', 'ATP'), ('WTA', 'WTA')])
    surface = forms.ChoiceField(
        choices=[('Hard', 'Hard'), ('Clay', 'Clay'), ('Grass', 'Grass'), ('Carpet', 'Carpet')]
    )
    best_of = forms.TypedChoiceField(choices=[(3, '3'), (5, '5')], coerce=int)

    player_1 = forms.CharField(max_length=100, strip=True)
    player_2 = forms.CharField(max_length=100, strip=True)
    player_1_rank = forms.IntegerField(min_value=1, max_value=5000)
    player_2_rank = forms.IntegerField(min_value=1, max_value=5000)

    pts_1 = forms.FloatField(min_value=0.0)
    pts_2 = forms.FloatField(min_value=0.0)
    odd_1 = forms.FloatField(min_value=1.01, max_value=1000.0)
    odd_2 = forms.FloatField(min_value=1.01, max_value=1000.0)

    tourney_date = forms.DateField(input_formats=['%Y-%m-%d'])
    tournament = forms.CharField(max_length=150, strip=True)
    round = forms.CharField(max_length=50, strip=True)
    series = forms.CharField(max_length=50, required=False, strip=True)

    def clean(self):
        cleaned_data = super().clean()
        p1 = cleaned_data.get('player_1', '')
        p2 = cleaned_data.get('player_2', '')
        if p1 and p2 and p1.lower() == p2.lower():
            raise forms.ValidationError("Player 1 and Player 2 must be different.")
        return cleaned_data
