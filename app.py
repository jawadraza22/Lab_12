"""Local Streamlit interface. Training is deliberately kept out of this file."""
import joblib
import pandas as pd
import streamlit as st

from features import MODEL_FILE, ROOT

st.set_page_config(page_title="Hourly bike demand", page_icon="🚲", layout="wide")
st.html(ROOT / "app.css")


@st.cache_resource
def load_models(path, modified_time):
    # The timestamp lets Streamlit reload the bundle after a new training run.
    return joblib.load(path)


def whole_number(raw, field, bounds):
    low, high = bounds
    text = raw.strip()
    if not text:
        return None, f"{field} is required. Enter a value from {low} to {high}."
    if not text.isascii() or not text.isdecimal() or len(text) > 9:
        return None, f"{field} must be a whole number from {low} to {high}."
    value = int(text)
    if not low <= value <= high:
        return None, f"{field} must be between {low} and {high}."
    return value, None


if not MODEL_FILE.is_file():
    st.error("Models are missing. Run python train_model.py in the project folder, then refresh.")
    st.stop()

models = load_models(MODEL_FILE, MODEL_FILE.stat().st_mtime_ns)
cutoff = models["cutoff"]
limits = models["limits"]
st.html(f"""
<div class="mast">
  <div class="brand">
    BIKE SHARE &nbsp; / &nbsp; OPERATIONS
  </div>
  <h1>Hourly bike demand</h1>
  <p>For dispatchers planning the next hour. At <b>{cutoff} or more rentals per hour</b>,
     check whether extra bikes are needed.</p>
</div>
""")

entry, output = st.columns([1.12, 1], gap="medium")
with entry:
    with st.form("prediction", border=False):
        st.html('<h2 class="section">Shift details</h2>')
        left, right = st.columns([1, 1.25])
        raw_hour = left.text_input("Start hour (0–23)", "23", key="hour")
        day = right.selectbox("Day type", ["Workday", "Weekend / holiday"], key="day")
        raw_previous = st.text_input("Previous hour (0–1,000 rentals)", "160", key="previous")
        raw_week = st.text_input("Same hour last week (0–1,000 rentals)", "171", key="week")
        submitted = st.form_submit_button("Predict", type="primary", width="stretch")

with output:
    errors = []
    if submitted:
        inputs = {"workday": int(day == "Workday")}
        for key, label, raw in [
            ("hour", "Start hour", raw_hour),
            ("last_hour", "Previous hour", raw_previous),
            ("last_week", "Same hour last week", raw_week),
        ]:
            inputs[key], problem = whole_number(raw, label, limits[key])
            if problem:
                errors.append(problem)

    if not submitted:
        st.html(f"""
        <section class="pending">
          <div class="eyebrow">NEXT HOUR</div>
          <h2>Ready to forecast</h2>
          <p>Enter both completed rental counts and select <b>Predict</b> to see the
          estimated demand and a separate alert for the {cutoff}-rental threshold.</p>
          <p class="example">The form starts with a real workday example. You can change any input.</p>
        </section>""")
    elif errors:
        # Render only the correction, even if the previous submission was valid.
        st.html('<h2 class="section">Check your inputs</h2>')
        for message in errors:
            st.error(message)
        st.markdown("Correct the input and select **Predict** again. "
                    "No forecast was generated for these inputs.")
    else:
        row = pd.DataFrame([inputs], columns=models["features"])
        estimate = float(models["regressor"].predict(row)[0])
        decision = int(models["classifier"].predict(row)[0])
        label = models["class_labels"][decision]
        hour = inputs["hour"]
        window = f"{hour:02d}:00 – {(hour + 1) % 24:02d}:00"
        status = "busy" if decision else "quiet"
        message = (f"Demand may reach {cutoff} rentals. Review available bikes before dispatch."
                   if decision else f"Demand is likely to stay below {cutoff} rentals. Monitor stock as usual.")
        disagreement = (estimate >= cutoff) != bool(decision)
        if disagreement:
            message = (f"The classifier expects at least {cutoff} rentals." if decision
                       else f"The classifier expects fewer than {cutoff} rentals.")
        st.html(f"""
        <div class="result">
          <div class="forecast">
            <div class="eyebrow">{day.upper()} &nbsp; · &nbsp; {window}</div>
            <div class="number">{estimate:,.2f} <span>rentals / hour</span></div>
            <div class="byline">Estimate &nbsp; · &nbsp; {models["regressor_name"]}</div>
          </div>
          <div class="decision {status}">
            <div class="eyebrow">ALERT &nbsp; · &nbsp; {models["classifier_name"].upper()}</div>
            <h2>{label}</h2>
            <p>{message}</p>
          </div>
        </div>""")
        # Compare the unrounded estimate. The classifier is independent of it.
        if disagreement:
            st.warning("The models disagree. Linear Regression estimates a count, while the "
                       "classifier learns which hours reach the cutoff. Check live station "
                       "stock, recent rentals and local events before acting.")
        if any(not models["training_min"][k] <= inputs[k] <= models["training_max"][k]
               for k in ("last_hour", "last_week")):
            st.warning("A count falls outside the training range. Verify the input and check live demand.")
        with st.expander("Check model outputs"):
            st.text(f"Unrounded estimate = {estimate!r}\nClassifier output = {decision}")
            st.caption(f"Previous hour: {inputs['last_hour']} rentals · "
                       f"Same hour last week: {inputs['last_week']} rentals")

st.html("""
<div class="foot"><b>Planning limit</b>
These estimates use network-wide rentals from Washington, DC in 2011–2012.
They cannot identify a shortage at a particular station. Check local availability before moving bikes.</div>
""")
