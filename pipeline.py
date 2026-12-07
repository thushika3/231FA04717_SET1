from pathlib import Path

from prefect import flow, task

from src.preprocessing import (
    load_data,
    preprocess_data
)

from src.train import (
    MODELS,
    train_model,
    evaluate_model,
    save_confusion,
    save_results
)


# Component 1: Data Loading
@task
def loading():

    df = load_data()

    return df


# Component 2: Preprocessing
@task
def preprocessing(df):

    return preprocess_data(df)


# Component 3: Model Training
@task
def training(name, X_train, y_train):

    model = train_model(
        name,
        X_train,
        y_train
    )

    return model


# Component 4: Model Evaluation
@task
def evaluation(name, model, X_test, y_test):

    metrics = evaluate_model(
        model,
        X_test,
        y_test
    )

    save_confusion(
        model,
        X_test,
        y_test,
        name
    )

    return metrics


# Component 5: Save Best Model
@task
def saving(models, results):

    return save_results(models, results)


# Main orchestration flow
@flow(
    name="Used Car Price Classification",
    log_prints=True
)
def car_pipeline():

    Path("outputs").mkdir(exist_ok=True)

    df = loading()

    X_train, X_test, y_train, y_test = preprocessing(df)

    models = {}
    results = {}

    for name in MODELS:

        model = training(
            name,
            X_train,
            y_train
        )

        models[name] = model

        results[name] = evaluation(
            name,
            model,
            X_test,
            y_test
        )

    return saving(models, results)


if __name__ == "__main__":

    car_pipeline()