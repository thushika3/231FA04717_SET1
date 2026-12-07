import pytest

from src.preprocessing import (
    load_data,
    preprocess_data,
    LABELS
)

from src.train import (
    MODELS,
    train_model,
    evaluate_model
)


@pytest.mark.parametrize("name", list(MODELS))
def test_training(name):

    X_train, X_test, y_train, y_test = preprocess_data(
        load_data()
    )

    model = train_model(
        name,
        X_train,
        y_train
    )

    predictions = model.predict(X_test)

    assert len(predictions) == len(y_test)

    assert set(predictions).issubset(LABELS)

    metrics = evaluate_model(
        model,
        X_test,
        y_test
    )

    assert 0 <= metrics["macro_f1"] <= 1


def test_performance():

    X_train, X_test, y_train, y_test = preprocess_data(
        load_data()
    )

    scores = []

    for name in MODELS:

        model = train_model(
            name,
            X_train,
            y_train
        )

        metrics = evaluate_model(
            model,
            X_test,
            y_test
        )

        scores.append(metrics["macro_f1"])

    # Minimum performance requirement
    assert max(scores) >= 0.60