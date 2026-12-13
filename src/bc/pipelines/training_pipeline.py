from zenml import pipeline

from bc.pipelines.steps import evaluate_model, export_model, load_data, train_model


@pipeline(enable_cache=False)
def breast_cancer_training(family: str = "logreg", hp: dict | None = None, threshold_mode: str = "fixed",
                           threshold: float = 0.5, register: bool = False):
    train_df, test_df, data_version = load_data()
    estimator, thr, cv_metrics, run_id = train_model(train_df, data_version, family, hp or {},
                                                     threshold_mode, threshold)
    report = evaluate_model(estimator, thr, cv_metrics, test_df, run_id)
    export_model(report, run_id, data_version, register)
