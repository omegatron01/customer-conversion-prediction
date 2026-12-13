import math
import os
import pickle

from flask import Flask, jsonify, render_template, request

# Find the model next to this file, wherever the app is run from
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE_DIR, 'model_1.0.bin'), 'rb') as f_in:
    dv, model = pickle.load(f_in)

# Allowed words for each text field
CHOICES = {
    'lead_source': ['events', 'organic_search', 'paid_ads', 'referral', 'social_media', 'NA'],
    'industry': ['education', 'finance', 'healthcare', 'manufacturing', 'retail', 'technology', 'other', 'NA'],
    'employment_status': ['employed', 'self_employed', 'student', 'unemployed', 'NA'],
    'location': ['africa', 'asia', 'australia', 'europe', 'middle_east', 'north_america', 'south_america', 'NA'],
}

# Highest allowed value for each number field (None means no limit)
NUMBERS = {
    'number_of_courses_viewed': None,
    'annual_income': None,
    'interaction_count': None,
    'lead_score': 1,
}

app = Flask(__name__)


def find_error(customer):
    """Return a message if something is wrong, otherwise None."""
    if not isinstance(customer, dict):
        return 'Send the customer as a JSON object'

    for field, allowed in CHOICES.items():
        if customer.get(field) not in allowed:
            return f'{field} must be one of: {", ".join(allowed)}'

    for field, highest in NUMBERS.items():
        value = customer.get(field)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            return f'{field} must be a number, 0 or more'
        if highest is not None and value > highest:
            return f'{field} cannot be more than {highest}'

    return None


def score(customers):
    """Conversion probability for each customer in a list."""
    return model.predict_proba(dv.transform(customers))[:, 1]


def what_if(customer, current):
    """Change one thing at a time and report the changes that raise the estimate most."""
    changes = []
    for field, allowed in CHOICES.items():
        changes += [(field, v) for v in allowed if v not in ('NA', customer[field])]
    changes += [(f, customer[f] + 1) for f in ('number_of_courses_viewed', 'interaction_count')]
    if customer['lead_score'] <= 0.9:
        changes.append(('lead_score', round(customer['lead_score'] + 0.1, 2)))

    scores = score([{**customer, field: value} for field, value in changes])

    best = {}  # keep only the best change for each field
    for (field, value), p in zip(changes, scores):
        gain = float(p - current)
        if gain >= 0.005 and gain > best.get(field, {}).get('gain', 0):
            best[field] = {'field': field, 'value': value, 'gain': gain}
    return sorted(best.values(), key=lambda c: c['gain'], reverse=True)[:3]


def by_source(customer):
    """The same lead, scored as if it came from each lead source."""
    sources = [s for s in CHOICES['lead_source'] if s != 'NA']
    scores = score([{**customer, 'lead_source': s} for s in sources])
    return sorted(([s, float(p)] for s, p in zip(sources, scores)), key=lambda x: x[1], reverse=True)


@app.route('/')
def home():
    return render_template('index.html', choices=CHOICES)


@app.route('/predict', methods=['POST'])
def predict():
    customer = request.get_json(silent=True)

    error = find_error(customer)
    if error:
        return jsonify({'error': error}), 400

    y_pred = score([customer])[0]

    return jsonify({
        'what_if': what_if(customer, y_pred),
        'by_source': by_source(customer),
        'conversion_probability': float(y_pred),
        'conversion': bool(y_pred >= 0.5),
    })


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=9696)