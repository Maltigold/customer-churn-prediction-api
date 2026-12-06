import pandas as pd

from churn.data import FEATURES, clean, load


def test_blank_total_charges_become_zero_for_new_customers():
    df = pd.DataFrame({"TotalCharges": [" ", "10.5"], "SeniorCitizen": [0, 1], "tenure": [0, 1]})
    out = clean(df)
    assert out["TotalCharges"].tolist() == [0.0, 10.5]
    assert out["SeniorCitizen"].tolist() == ["No", "Yes"]


def test_loaded_data_is_complete():
    df = load()
    assert len(df) == 7043
    assert df[FEATURES].notna().all().all()
    assert set(df["Churn"].unique()) == {0, 1}
