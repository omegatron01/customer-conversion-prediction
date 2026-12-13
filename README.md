# Lead conversion predictor

Estimates how likely a lead is to sign up for a course, and shows which single change would raise that estimate.

**Live demo:** https://customer-conversion-prediction.vercel.app

![Screenshot of the app](docs/screenshot.png)

## What it does

- Predicts conversion probability from eight details about a lead, updating as you type
- Suggests up to three changes that would raise the estimate
- Rejects missing or invalid input with a clear error message

## Model

Logistic regression (`C=1.0`) with one-hot encoding through `DictVectorizer`.

| Measure | ROC AUC |
|---|---|
| 5-fold cross-validation | 0.822 ± 0.036 |
| Held-out test set (20%) | 0.817 |

The data is the [course lead scoring dataset](https://raw.githubusercontent.com/alexeygrigorev/datasets/master/course_lead_scoring.csv): 1,462 leads, of which about 62% converted.

## Built with

Python, scikit-learn, Flask, HTML/CSS/JavaScript, Docker, Vercel

## Run it locally

```bash
git clone https://github.com/omegatron01/Customer-Conversion-Prediction.git
cd Customer-Conversion-Prediction
python -m venv venv
venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:9696.

With Docker:

```bash
docker build -t lead-predictor .
docker run -p 9696:9696 lead-predictor
```

## API

`POST /predict`

```json
{
  "lead_source": "events",
  "industry": "healthcare",
  "employment_status": "unemployed",
  "location": "australia",
  "number_of_courses_viewed": 5,
  "annual_income": 78796,
  "interaction_count": 3,
  "lead_score": 0.69
}
```

The response contains `conversion_probability` (about 0.827 here), `conversion` (true at 0.5 or above) and `what_if` (suggested changes). Invalid input returns status 400 with an `error` message.

## Retrain the model

Download the dataset into the project folder as `course_lead_scoring.csv`, then:

```bash
pip install pandas
python source_file.py
```

## Limitations

- The dataset is small, so scores vary between cross-validation folds.
- The model was not tuned, and the 0.5 threshold was not chosen against business costs.
- Suggestions show what the model associates with conversion. They do not prove that a change will cause it.