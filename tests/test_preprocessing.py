from src.preprocessing import (
    load_data,
    preprocess_data,
    make_preprocessor
)


def test_loading():

    df = load_data()

    assert df.shape == (600, 8)

    assert set(df.price_band) == {
        "budget",
        "mid_range",
        "premium"
    }


def test_preprocessing():

    X_train, X_test, y_train, y_test = preprocess_data(
        load_data()
    )

    assert len(X_train) == 480

    assert len(X_test) == 120

    # Ensure training and testing data do not overlap
    assert set(X_train.index).isdisjoint(
        X_test.index
    )

    preprocessor = make_preprocessor()

    train = preprocessor.fit_transform(X_train)

    test = preprocessor.transform(X_test)

    assert train.shape[1] == test.shape[1]

    # Test missing and unknown values
    sample = X_test.iloc[:1].copy()

    sample.loc[:, "kilometers_driven"] = float("nan")

    sample.loc[:, "fuel_type"] = "unseen"

    assert (
        preprocessor.transform(sample).shape[1]
        == train.shape[1]
    )