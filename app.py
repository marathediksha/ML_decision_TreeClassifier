"""Single-file Django frontend for decision_tree_model.pkl.

Run locally:  python app.py                (http://127.0.0.1:8000)
Deploy:       gunicorn app:application
"""
import os
import pickle
import sys
from functools import lru_cache
from pathlib import Path

import pandas as pd
from django.conf import settings

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "decision_tree_model.pkl"

# --------------------------------------------------------------------------
# Template (kept inline so everything lives in this one file)
# --------------------------------------------------------------------------
INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Loan decision check</title>
<style>
  :root {
    --bg: #eef2f4; --panel: #ffffff; --ink: #14222b; --muted: #5b6b75;
    --line: #cfd9df; --accent: #0f5c63; --ok: #17603f; --no: #8c2f2b;
  }
  @media (prefers-color-scheme: dark) {
    :root { --bg: #0f1a20; --panel: #17252d; --ink: #e8eef1; --muted: #9db0ba;
            --line: #2c3f4a; --accent: #5cc0c8; --ok: #1f7a50; --no: #a8403b; }
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--ink);
         font: 16px/1.5 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
  .page { max-width: 1150px; margin: 0 auto; padding: 2.5rem 1.25rem 3rem; }
  h1, h2 { font-family: Georgia, "Iowan Old Style", serif; font-weight: 600; }
  h1 { font-size: 2.2rem; margin: 0 0 .25rem; }
  .lede { color: var(--muted); margin: 0 0 2rem; max-width: 60ch; }
  .layout { display: grid; grid-template-columns: 3fr 2fr; gap: 2rem; align-items: start; }
  @media (max-width: 860px) { .layout { grid-template-columns: 1fr; } }
  fieldset { border: 1px solid var(--line); border-radius: 8px; background: var(--panel);
             margin: 0 0 1.25rem; padding: 1rem 1.25rem 1.25rem; }
  legend { font-weight: 600; padding: 0 .5rem; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem 1.25rem; }
  @media (max-width: 520px) { .grid { grid-template-columns: 1fr; } }
  label { display: block; font-size: .9rem; color: var(--muted); margin-bottom: .25rem; }
  input, select { width: 100%; padding: .55rem .65rem; font: inherit; color: var(--ink);
                  background: var(--bg); border: 1px solid var(--line); border-radius: 6px; }
  input:focus-visible, select:focus-visible, button:focus-visible {
    outline: 3px solid var(--accent); outline-offset: 1px; }
  .err { color: var(--no); font-size: .85rem; margin: .25rem 0 0; }
  .form-error { border: 1px solid var(--no); border-radius: 8px; padding: .75rem 1rem;
                margin-bottom: 1.25rem; color: var(--no); background: var(--panel); }
  button { width: 100%; padding: .8rem 1rem; font: inherit; font-weight: 600; cursor: pointer;
           color: #fff; background: var(--accent); border: 0; border-radius: 8px; }
  @media (prefers-color-scheme: dark) { button { color: #08171b; } }
  button:hover { filter: brightness(1.08); }
  .result { position: sticky; top: 1.5rem; }
  .empty { border: 1px dashed var(--line); border-radius: 8px; padding: 1.25rem; color: var(--muted); }
  .verdict { border-radius: 8px; padding: 1.25rem 1.4rem; color: #fff; margin-bottom: 1.25rem; }
  .verdict h2 { margin: 0; font-size: 1.8rem; color: #fff; }
  .verdict p { margin: .35rem 0 0; }
  .verdict.ok { background: var(--ok); } .verdict.no { background: var(--no); }
  .result h3 { margin: 0 0 .5rem; font-size: 1.05rem; }
  .tablewrap { overflow-x: auto; background: var(--panel); border: 1px solid var(--line); border-radius: 8px; }
  table { border-collapse: collapse; width: 100%; font-size: .9rem; }
  th, td { text-align: left; padding: .5rem .75rem; border-bottom: 1px solid var(--line); vertical-align: top; }
  tr:last-child td { border-bottom: 0; }
  th { color: var(--muted); font-weight: 600; }
  .note { color: var(--muted); font-size: .85rem; margin-top: .75rem; }
</style>
</head>
<body>
<main class="page">
  <h1>Loan decision check</h1>
  <p class="lede">Enter an applicant&rsquo;s details to see what the decision tree predicts.</p>

  <div class="layout">
    <form method="post" novalidate>
      {% csrf_token %}
      {% if form.non_field_errors %}
        <div class="form-error" role="alert">{{ form.non_field_errors|join:" " }}</div>
      {% endif %}
      {% for title, fields in groups %}
        <fieldset>
          <legend>{{ title }}</legend>
          <div class="grid">
            {% for f in fields %}
              <div>
                <label for="{{ f.id_for_label }}">{{ f.label }}</label>
                {{ f }}
                {% for e in f.errors %}<p class="err">{{ e }}</p>{% endfor %}
              </div>
            {% endfor %}
          </div>
        </fieldset>
      {% endfor %}
      <button type="submit">Check application</button>
    </form>

    <section class="result" aria-live="polite">
      {% if result %}
        <div class="verdict {{ result.css }}">
          <h2>{{ result.title }}</h2>
          <p>The loan is {{ result.share }} of annual income.</p>
        </div>
        <h3>How the model decided</h3>
        <div class="tablewrap">
          <table>
            <thead><tr><th>Factor</th><th>Your value</th><th>Group you fell in</th></tr></thead>
            <tbody>
              {% for r in result.steps %}
                <tr><td>{{ r.factor }}</td><td>{{ r.value }}</td><td>{{ r.rule }}</td></tr>
              {% endfor %}
            </tbody>
          </table>
        </div>
        <p class="note">A model prediction, not a lending decision.</p>
      {% else %}
        <div class="empty">Fill in the details and select <strong>Check application</strong> to see the result.</div>
      {% endif %}
    </section>
  </div>
</main>
</body>
</html>
"""

# --------------------------------------------------------------------------
# Django configuration (must happen before importing forms/views machinery)
# --------------------------------------------------------------------------
ON_RENDER = "RENDER" in os.environ  # Render sets this variable
RENDER_HOST = os.environ.get("RENDER_EXTERNAL_HOSTNAME")

if not settings.configured:
    hosts = os.environ.get("DJANGO_ALLOWED_HOSTS", "localhost,127.0.0.1,[::1]").split(",")
    if RENDER_HOST:
        hosts.append(RENDER_HOST)
    settings.configure(
        DEBUG=os.environ.get("DJANGO_DEBUG", "0" if ON_RENDER else "1") == "1",
        SECRET_KEY=os.environ.get("DJANGO_SECRET_KEY", "dev-only-change-me"),
        ALLOWED_HOSTS=hosts,
        CSRF_TRUSTED_ORIGINS=[f"https://{RENDER_HOST}"] if RENDER_HOST else [],
        # Render terminates HTTPS at its proxy and forwards plain HTTP to the app.
        SECURE_PROXY_SSL_HEADER=("HTTP_X_FORWARDED_PROTO", "https"),
        ROOT_URLCONF=__name__,
        MIDDLEWARE=[
            "django.middleware.security.SecurityMiddleware",
            "django.middleware.common.CommonMiddleware",
            "django.middleware.csrf.CsrfViewMiddleware",
        ],
        INSTALLED_APPS=[],
        TEMPLATES=[{
            "BACKEND": "django.template.backends.django.DjangoTemplates",
            "OPTIONS": {
                "loaders": [("django.template.loaders.locmem.Loader", {"index.html": INDEX_HTML})],
            },
        }],
        DEFAULT_AUTO_FIELD="django.db.models.AutoField",
        USE_TZ=True,
    )

from django import forms  # noqa: E402
from django.core.management import execute_from_command_line  # noqa: E402
from django.core.wsgi import get_wsgi_application  # noqa: E402
from django.shortcuts import render  # noqa: E402
from django.urls import path  # noqa: E402

# --------------------------------------------------------------------------
# Model and encodings
# --------------------------------------------------------------------------
# Same codes LabelEncoder produced in the notebook (alphabetical order).
GENDER = {"Female": 0, "Male": 1}
EDUCATION = {"Associate": 0, "Bachelor": 1, "Doctorate": 2, "High School": 3, "Master": 4}
HOME = {"Mortgage": 0, "Other": 1, "Own": 2, "Rent": 3}
INTENT = {"Debt consolidation": 0, "Education": 1, "Home improvement": 2,
          "Medical": 3, "Personal": 4, "Venture": 5}
DEFAULTS = {"No": 0, "Yes": 1}
CATEGORIES = {
    "person_gender": GENDER,
    "person_education": EDUCATION,
    "person_home_ownership": HOME,
    "loan_intent": INTENT,
    "previous_loan_defaults_on_file": DEFAULTS,
}
LABELS = {
    "person_age": "Age",
    "person_gender": "Gender",
    "person_education": "Education",
    "person_income": "Annual income",
    "person_emp_exp": "Work experience (years)",
    "person_home_ownership": "Home ownership",
    "loan_amnt": "Loan amount",
    "loan_intent": "Loan purpose",
    "loan_int_rate": "Interest rate (%)",
    "loan_percent_income": "Loan as share of income",
    "cb_person_cred_hist_length": "Credit history (years)",
    "credit_score": "Credit score",
    "previous_loan_defaults_on_file": "Previous loan default",
}
APPROVED = 1  # loan_status value that means "approved"


@lru_cache(maxsize=1)
def load_model():
    # Only load pickle files you trust: unpickling can run code.
    with MODEL_PATH.open("rb") as f:
        return pickle.load(f)


def show_value(feature, value):
    if feature in CATEGORIES:
        return next(k for k, v in CATEGORIES[feature].items() if v == value)
    if feature in ("person_income", "loan_amnt"):
        return f"{value:,.0f}"
    return f"{value:g}"


def decision_summary(model, row):
    """Merge the rules on this application's path into one line per factor."""
    tree = model.tree_
    limits = {}  # feature -> [low, high], in the order the tree first uses them
    for node in model.decision_path(row).indices:
        if tree.children_left[node] == tree.children_right[node]:  # leaf
            continue
        feature = model.feature_names_in_[tree.feature[node]]
        threshold = tree.threshold[node]
        bounds = limits.setdefault(feature, [float("-inf"), float("inf")])
        if row.iloc[0][feature] <= threshold:
            bounds[1] = min(bounds[1], threshold)
        else:
            bounds[0] = max(bounds[0], threshold)

    def fmt(x):
        return f"{x:,.0f}" if abs(x) >= 1000 else f"{x:.4g}"

    lines = []
    for feature, (low, high) in limits.items():
        if feature in CATEGORIES:
            rule = " or ".join(k for k, v in CATEGORIES[feature].items() if low < v <= high)
        elif low == float("-inf"):
            rule = f"At most {fmt(high)}"
        elif high == float("inf"):
            rule = f"Above {fmt(low)}"
        else:
            rule = f"Above {fmt(low)}, up to {fmt(high)}"
        lines.append({"factor": LABELS[feature],
                      "value": show_value(feature, row.iloc[0][feature]),
                      "rule": rule})
    return lines


# --------------------------------------------------------------------------
# Form
# --------------------------------------------------------------------------
def choices(mapping):
    return [(k, k) for k in mapping]


class ApplicationForm(forms.Form):
    person_age = forms.IntegerField(label="Age", min_value=18, max_value=100, initial=28)
    person_gender = forms.ChoiceField(label="Gender", choices=choices(GENDER))
    person_education = forms.ChoiceField(label="Education", choices=choices(EDUCATION), initial="Bachelor")
    person_emp_exp = forms.IntegerField(label="Work experience (years)", min_value=0, max_value=80, initial=4)
    person_income = forms.IntegerField(label="Annual income", min_value=1000, max_value=10_000_000, initial=65000)
    person_home_ownership = forms.ChoiceField(label="Home ownership", choices=choices(HOME), initial="Rent")

    loan_amnt = forms.IntegerField(label="Loan amount", min_value=500, max_value=100_000, initial=10000)
    loan_intent = forms.ChoiceField(label="Loan purpose", choices=choices(INTENT))
    loan_int_rate = forms.FloatField(label="Interest rate (%)", min_value=1, max_value=40, initial=11.0,
                                     widget=forms.NumberInput(attrs={"step": "0.01"}))

    credit_score = forms.IntegerField(label="Credit score", min_value=300, max_value=850, initial=640)
    cb_person_cred_hist_length = forms.IntegerField(label="Credit history (years)", min_value=0,
                                                    max_value=60, initial=4)
    previous_loan_defaults_on_file = forms.ChoiceField(label="Previous loan default on file?",
                                                       choices=choices(DEFAULTS), initial="No")

    GROUPS = [
        ("Applicant", ["person_age", "person_gender", "person_education",
                       "person_emp_exp", "person_income", "person_home_ownership"]),
        ("Loan", ["loan_amnt", "loan_intent", "loan_int_rate"]),
        ("Credit record", ["credit_score", "cb_person_cred_hist_length",
                           "previous_loan_defaults_on_file"]),
    ]

    def clean(self):
        data = super().clean()
        age, exp = data.get("person_age"), data.get("person_emp_exp")
        if age is not None and exp is not None and age - exp < 14:
            raise forms.ValidationError(
                "Work experience is too high for this age. Correct one of them and check again.")
        return data

    def grouped(self):
        return [(title, [self[name] for name in names]) for title, names in self.GROUPS]


# --------------------------------------------------------------------------
# View and URLs
# --------------------------------------------------------------------------
def index(request):
    result = None
    if request.method == "POST":
        form = ApplicationForm(request.POST)
        if form.is_valid():
            d = form.cleaned_data
            values = {name: (CATEGORIES[name][d[name]] if name in CATEGORIES else d[name])
                      for name in d}
            # The training data stores this ratio rounded to two decimals.
            values["loan_percent_income"] = round(d["loan_amnt"] / d["person_income"], 2)

            model = load_model()
            row = pd.DataFrame([values])[list(model.feature_names_in_)]
            approved = model.predict(row)[0] == APPROVED
            result = {
                "css": "ok" if approved else "no",
                "title": "Likely approved" if approved else "Likely rejected",
                "share": f"{d['loan_amnt'] / d['person_income']:.0%}",
                "steps": decision_summary(model, row),
            }
    else:
        form = ApplicationForm()
    return render(request, "index.html", {"form": form, "groups": form.grouped(), "result": result})


urlpatterns = [path("", index)]

# WSGI entry point for production servers:  gunicorn app:application
application = get_wsgi_application()

if __name__ == "__main__":
    if not MODEL_PATH.exists():
        sys.exit("Put decision_tree_model.pkl in the same folder as app.py, then run again.")
    args = sys.argv[1:] or ["runserver"]
    execute_from_command_line([sys.argv[0], *args])
