"""Run after training. Check the Streamlit form against independent Python calls."""
import joblib
import pandas as pd
from streamlit.testing.v1 import AppTest

from features import MODEL_FILE, ROOT


def main():
    if not MODEL_FILE.exists():
        raise SystemExit("Run python train_model.py first.")
    models = joblib.load(MODEL_FILE)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not app.exception and not app.text

    def submit(hour, workday, previous, week):
        app.text_input(key="hour").set_value(str(hour))
        app.selectbox(key="day").select("Workday" if workday else "Weekend / holiday")
        app.text_input(key="previous").set_value(str(previous))
        app.text_input(key="week").set_value(str(week))
        app.button[0].click().run()
        assert not app.exception, app.exception

    def check_valid(values, expected_class, mismatch=False):
        # Build the row separately from app.py so a swapped field would be caught.
        row = pd.DataFrame([values], columns=["hour", "workday", "last_hour", "last_week"])
        estimate = float(models["regressor"].predict(row)[0])
        decision = int(models["classifier"].predict(row)[0])
        submit(*values)
        assert not app.error
        assert decision == expected_class
        assert app.text[0].value == (f"Unrounded estimate = {estimate!r}\n"
                                     f"Classifier output = {decision}")
        cards = "".join(item.value for item in app.get("html"))
        assert models["class_labels"][decision] in cards and f"{estimate:,.2f}" in cards
        assert any("models disagree" in w.value for w in app.warning) == mismatch
        print("PASS", values, "unrounded estimate =", estimate, "class =", decision)

    check_valid([7, 0, 35, 42], 0)
    check_valid([23, 1, 160, 171], 1)
    for values, field in [
        ([23, 1, 1001, 171], "Previous hour"),
        ([23, 1, "", 171], "Previous hour"),
        ([23, 1, 160, "abc"], "Same hour last week"),
        ([24, 1, 160, 171], "Start hour"),
        ([7, 0, "2.7", 42], "Previous hour"),
    ]:
        submit(*values)
        assert app.error and field in app.error[0].value
        assert not app.text and not app.expander
        assert all('class="result"' not in item.value for item in app.get("html"))
        print("PASS", values, app.error[0].value)
    check_valid([6, 1, 34, 64], 0, mismatch=True)
    check_valid([23, 0, 138, 94], 1, mismatch=True)
    print("All nine checks passed.")


if __name__ == "__main__":
    main()
