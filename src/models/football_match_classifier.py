import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, RobustScaler
from sklearn.utils.validation import check_consistent_length, check_is_fitted

from src.models.feature_transformer import FeatureTransformer, match_kickoff
from src.models.torch_mlp_classifier import TorchMLPClassifier


class FootballMatchClassifier(ClassifierMixin, BaseEstimator):
    """Train a match-prediction pipeline with a strict chronological holdout.

    validation_fraction reserves the latest raw fixtures before preprocessing.
    Only the earlier training fixtures fit the history, encoders, and scalers.
    Validation and prediction never add their results to that fitted history.
    """

    def __init__(
        self,
        hidden_size=32,
        epochs=1000,
        lr=0.01,
        class_weight=None,
        random_state=None,
        validation_fraction=0.1,
        early_stopping_patience=None,
        rare_threshold_percentile=25,
    ):
        self.hidden_size = hidden_size
        self.epochs = epochs
        self.lr = lr
        self.class_weight = class_weight
        self.random_state = random_state
        self.validation_fraction = validation_fraction
        self.early_stopping_patience = early_stopping_patience
        self.rare_threshold_percentile = rare_threshold_percentile

    def fit(self, X, y):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a DataFrame of raw match fixtures.")
        check_consistent_length(X, y)
        if not 0 <= self.validation_fraction < 1:
            raise ValueError("validation_fraction must be in [0, 1).")

        # Sort fixtures and labels together; a label belongs to its input row.
        kickoff = match_kickoff(X)
        order = np.argsort(kickoff.to_numpy(), kind="stable")
        X_ordered = X.iloc[order]
        y_ordered = np.asarray(y)[order]
        validation_size = int(len(X) * self.validation_fraction)
        if len(X) == 0 or (
            self.validation_fraction > 0 and validation_size == 0
        ):
            raise ValueError(
                "Not enough matches for a training/validation split."
            )
        if self.early_stopping_patience is not None and validation_size == 0:
            raise ValueError("Early stopping requires a validation holdout.")
        split = len(X) - validation_size
        X_fit, y_fit = X_ordered.iloc[:split], y_ordered[:split]

        preprocessor = Pipeline([
            ("feature_engineering", FeatureTransformer(
                rare_threshold_percentile=self.rare_threshold_percentile
            )),
            ("robust", RobustScaler()),
            ("minmax", MinMaxScaler(clip=True)),
        ])
        X_fit_transformed = preprocessor.fit_transform(X_fit, y_fit)
        classifier = TorchMLPClassifier(
            hidden_size=self.hidden_size,
            epochs=self.epochs,
            lr=self.lr,
            class_weight=self.class_weight,
            random_state=self.random_state,
            # The wrapper already separated raw validation fixtures.
            validation_fraction=0,
            early_stopping_patience=self.early_stopping_patience,
        )
        if validation_size:
            X_val = preprocessor.transform(X_ordered.iloc[split:])
            classifier.fit(
                X_fit_transformed, y_fit,
                X_val=X_val, y_val=y_ordered[split:],
            )
        else:
            classifier.fit(X_fit_transformed, y_fit)

        self.preprocessor_ = preprocessor
        self.classifier_ = classifier
        self.pipeline_ = Pipeline([
            *preprocessor.steps, ("classifier", classifier),
        ])
        self.classes_ = classifier.classes_
        self.train_losses_ = classifier.train_losses_
        self.val_losses_ = classifier.val_losses_
        return self

    def predict(self, X):
        check_is_fitted(self, "pipeline_")
        return self.pipeline_.predict(X)

    def predict_proba(self, X):
        check_is_fitted(self, "pipeline_")
        return self.pipeline_.predict_proba(X)
