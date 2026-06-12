from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import optuna
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Lasso, LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder

from ml_factory.common.artifacts import ArtifactStore, ModelArtifact
from ml_factory.common.config import get_settings
from ml_factory.common.schemas import ProblemType, TrainingResponse
from ml_factory.common.utils import to_jsonable


try:
    from xgboost import XGBClassifier, XGBRegressor
except Exception:  # pragma: no cover - optional runtime dependency
    XGBClassifier = None
    XGBRegressor = None

try:
    from lightgbm import LGBMClassifier, LGBMRegressor
except Exception:  # pragma: no cover - optional runtime dependency
    LGBMClassifier = None
    LGBMRegressor = None

try:
    import shap
except Exception:  # pragma: no cover - optional runtime dependency
    shap = None


CLASSIFICATION_TYPES = {ProblemType.binary_classification, ProblemType.multiclass_classification, ProblemType.text_classification}
optuna.logging.set_verbosity(optuna.logging.WARNING)
logger = logging.getLogger(__name__)


class SupervisedTrainingAgent:
    def __init__(self, store: ArtifactStore | None = None, hpo_trials: int | None = None) -> None:
        self.store = store or ArtifactStore()
        self.hpo_trials = hpo_trials or get_settings().hpo_trials

    def train(
        self,
        *,
        run_id: str,
        features_path: Path,
        target_path: Path,
        metadata_path: Path,
        problem_type: ProblemType,
        dataset_hash: str,
        target_column: str | None,
        quality_report: dict[str, Any],
        feedback: dict[str, Any] | None = None,
    ) -> TrainingResponse:
        X = self.store.load_dataframe(Path(features_path))
        y_raw = self.store.load_dataframe(Path(target_path))["target"]
        metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
        preprocessor = joblib.load(metadata["preprocessor_path"])
        feedback = feedback or {}

        is_classification = problem_type in CLASSIFICATION_TYPES
        y, label_mapping = self._prepare_target(y_raw, is_classification)
        X_train, X_val, y_train, y_val = self._holdout_split(X, y, metadata, is_classification)

        # SMOTE may only see training rows; resampling happens per CV fold inside
        # _optimize_model so synthetic points never leak into a fold's validation part.
        if is_classification:
            def resample(X_part: pd.DataFrame, y_part: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
                X_res, y_res = self._apply_smote_if_safe(X_part, pd.Series(y_part), feedback)
                return X_res, np.asarray(y_res)
        else:
            def resample(X_part: pd.DataFrame, y_part: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
                return X_part, y_part

        model_factories = self._model_factories(problem_type, feedback)
        candidates: list[dict[str, Any]] = []
        trials_per_model = max(1, self.hpo_trials // max(1, len(model_factories)))
        for name, factory in model_factories.items():
            try:
                best_model, params, cv_score = self._optimize_model(factory, X_train, y_train, is_classification, trials_per_model, resample)
            except Exception as exc:
                logger.warning("model_family_failed", extra={"mlf_model_family": name, "mlf_error": str(exc)})
                continue
            metrics = self._score(best_model, X_train, y_train, X_val, y_val, is_classification)
            metrics["cv_score"] = cv_score
            diagnostics = {
                "overfit": metrics["train_score"] - metrics["validation_score"] > 0.12,
                "underfit": metrics["train_score"] < 0.40,
                "train_validation_gap": metrics["train_score"] - metrics["validation_score"],
            }
            candidates.append({"name": name, "model": best_model, "params": params, "metrics": metrics, "diagnostics": diagnostics})

        if not candidates:
            raise RuntimeError("All supervised model families failed during training")
        viable = [candidate for candidate in candidates if not candidate["diagnostics"]["overfit"]]
        # Select the family by its cross-validated score, not the holdout score:
        # picking the holdout winner would reuse the holdout for selection and bias
        # the reported metrics upward again.
        best = max(viable or candidates, key=lambda item: item["metrics"]["cv_score"])
        model = best["model"]
        importances = self._feature_importances(model, X.columns.tolist())
        shap_explainer, shap_background = self._build_shap(model, X_train)
        confidence_projection = self._confidence_projection(model, X_val, is_classification)

        artifact = ModelArtifact(
            run_id=run_id,
            problem_type=problem_type,
            algorithm=best["name"],
            model=model,
            preprocessor=preprocessor,
            feature_names=X.columns.tolist(),
            target_column=target_column,
            training_statistics=metadata.get("training_statistics", {}),
            metrics=best["metrics"],
            dataset_hash=dataset_hash,
            hyperparameters=best["params"],
            feature_importances=importances,
            shap_explainer=shap_explainer,
            shap_background=shap_background,
            label_mapping=label_mapping,
            quality_report=quality_report,
            representative_rows=X.head(5).to_dict(orient="records"),
        )
        artifact_path = self.store.save_artifact(artifact)
        diagnostics = {**best["diagnostics"], "confidence_projection": confidence_projection}
        return TrainingResponse(
            run_id=run_id,
            artifact_path=artifact_path,
            problem_type=problem_type,
            algorithm=best["name"],
            metrics=best["metrics"],
            hyperparameters=best["params"],
            feature_importances=importances,
            diagnostics=to_jsonable(diagnostics),
        )

    def _prepare_target(self, y: pd.Series, is_classification: bool) -> tuple[np.ndarray, dict[str, Any]]:
        if not is_classification:
            return pd.to_numeric(y, errors="coerce").fillna(pd.to_numeric(y, errors="coerce").median()).to_numpy(), {}
        encoder = LabelEncoder()
        encoded = encoder.fit_transform(y.astype(str))
        return encoded, {str(index): label for index, label in enumerate(encoder.classes_.tolist())}

    def _apply_smote_if_safe(self, X: pd.DataFrame, y: pd.Series, feedback: dict[str, Any]) -> tuple[pd.DataFrame, pd.Series]:
        counts = y.value_counts()
        if len(counts) < 2:
            return X, y
        minority_ratio = counts.min() / counts.max()
        min_class = int(counts.min())
        if minority_ratio >= 0.40 or min_class < 3:
            return X, y
        k_neighbors = min(5, min_class - 1)
        sampler = SMOTE(random_state=42, k_neighbors=k_neighbors)
        X_resampled, y_resampled = sampler.fit_resample(X, y)
        return pd.DataFrame(X_resampled, columns=X.columns), pd.Series(y_resampled)

    def _model_factories(self, problem_type: ProblemType, feedback: dict[str, Any]) -> dict[str, Callable[[optuna.Trial], Any]]:
        shallow = feedback.get("diagnosis") == "overfit" or feedback.get("overfit") is True
        if problem_type in CLASSIFICATION_TYPES:
            factories: dict[str, Callable[[optuna.Trial], Any]] = {
                "logistic_regression": lambda t: LogisticRegression(
                    C=t.suggest_float("C", 0.01, 10.0, log=True), max_iter=1000, class_weight="balanced"
                ),
                "random_forest": lambda t: RandomForestClassifier(
                    n_estimators=t.suggest_int("n_estimators", 100, 350),
                    max_depth=t.suggest_int("max_depth", 3, 8 if shallow else 18),
                    min_samples_leaf=t.suggest_int("min_samples_leaf", 1 if not shallow else 3, 12),
                    random_state=42,
                    n_jobs=-1,
                    class_weight="balanced",
                ),
                "gradient_boosting": lambda t: GradientBoostingClassifier(
                    n_estimators=t.suggest_int("n_estimators", 50, 240),
                    learning_rate=t.suggest_float("learning_rate", 0.02, 0.25, log=True),
                    max_depth=t.suggest_int("max_depth", 2, 4 if shallow else 6),
                    random_state=42,
                ),
            }
            if XGBClassifier is not None:
                factories["xgboost"] = lambda t: XGBClassifier(
                    n_estimators=t.suggest_int("n_estimators", 80, 300),
                    max_depth=t.suggest_int("max_depth", 2, 5 if shallow else 8),
                    learning_rate=t.suggest_float("learning_rate", 0.02, 0.2, log=True),
                    subsample=t.suggest_float("subsample", 0.65, 1.0),
                    colsample_bytree=t.suggest_float("colsample_bytree", 0.65, 1.0),
                    eval_metric="logloss",
                    random_state=42,
                )
            if LGBMClassifier is not None:
                factories["lightgbm"] = lambda t: LGBMClassifier(
                    n_estimators=t.suggest_int("n_estimators", 80, 300),
                    max_depth=t.suggest_int("max_depth", 2, 5 if shallow else 10),
                    learning_rate=t.suggest_float("learning_rate", 0.02, 0.2, log=True),
                    num_leaves=t.suggest_int("num_leaves", 8, 48),
                    random_state=42,
                    verbose=-1,
                )
            return factories

        factories = {
            "ridge": lambda t: Ridge(alpha=t.suggest_float("alpha", 0.01, 50.0, log=True)),
            "lasso": lambda t: Lasso(alpha=t.suggest_float("alpha", 0.0001, 5.0, log=True), max_iter=5000),
            "random_forest": lambda t: RandomForestRegressor(
                n_estimators=t.suggest_int("n_estimators", 100, 350),
                max_depth=t.suggest_int("max_depth", 3, 8 if shallow else 18),
                min_samples_leaf=t.suggest_int("min_samples_leaf", 1 if not shallow else 3, 12),
                random_state=42,
                n_jobs=-1,
            ),
            "gradient_boosting": lambda t: GradientBoostingRegressor(
                n_estimators=t.suggest_int("n_estimators", 50, 240),
                learning_rate=t.suggest_float("learning_rate", 0.02, 0.25, log=True),
                max_depth=t.suggest_int("max_depth", 2, 4 if shallow else 6),
                random_state=42,
            ),
        }
        if XGBRegressor is not None:
            factories["xgboost"] = lambda t: XGBRegressor(
                n_estimators=t.suggest_int("n_estimators", 80, 300),
                max_depth=t.suggest_int("max_depth", 2, 5 if shallow else 8),
                learning_rate=t.suggest_float("learning_rate", 0.02, 0.2, log=True),
                subsample=t.suggest_float("subsample", 0.65, 1.0),
                colsample_bytree=t.suggest_float("colsample_bytree", 0.65, 1.0),
                random_state=42,
            )
        if LGBMRegressor is not None:
            factories["lightgbm"] = lambda t: LGBMRegressor(
                n_estimators=t.suggest_int("n_estimators", 80, 300),
                max_depth=t.suggest_int("max_depth", 2, 5 if shallow else 10),
                learning_rate=t.suggest_float("learning_rate", 0.02, 0.2, log=True),
                num_leaves=t.suggest_int("num_leaves", 8, 48),
                random_state=42,
                verbose=-1,
            )
        return factories

    def _holdout_split(
        self, X: pd.DataFrame, y: np.ndarray, metadata: dict[str, Any], is_classification: bool
    ) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
        # Prefer the split published by feature engineering: the preprocessor was fit
        # without those rows, so they are a genuinely unseen holdout. Fall back to a
        # local split for metadata produced before validation_positions existed.
        validation_positions = metadata.get("validation_positions")
        if validation_positions:
            validation_positions = np.asarray(validation_positions, dtype=int)
            train_positions = np.setdiff1d(np.arange(len(X)), validation_positions)
            return X.iloc[train_positions], X.iloc[validation_positions], y[train_positions], y[validation_positions]
        stratify = y if is_classification and pd.Series(y).nunique() > 1 and pd.Series(y).value_counts().min() >= 2 else None
        return train_test_split(X, y, test_size=0.2, random_state=42, stratify=stratify)

    def _cv_splits(self, X: pd.DataFrame, y: np.ndarray, is_classification: bool) -> list[tuple[np.ndarray, np.ndarray]]:
        max_splits = 5 if len(X) >= 500 else 3
        if is_classification:
            class_counts = pd.Series(y).value_counts()
            n_splits = int(min(max_splits, class_counts.min()))
            if n_splits >= 2:
                return list(StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42).split(X, y))
        n_splits = max(2, min(max_splits, len(X) // 2))
        return list(KFold(n_splits=n_splits, shuffle=True, random_state=42).split(X))

    def _optimize_model(
        self,
        factory: Callable[[optuna.Trial], Any],
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        is_classification: bool,
        n_trials: int,
        resample: Callable[[pd.DataFrame, np.ndarray], tuple[pd.DataFrame, np.ndarray]],
    ) -> tuple[Any, dict[str, Any], float]:
        # Hyperparameters are scored by inner CV on the training data only. Scoring
        # them on the final holdout would let the search overfit the holdout and
        # report perfect-looking validation metrics (observed as 1.0 on small data).
        splits = self._cv_splits(X_train, y_train, is_classification)

        def objective(trial: optuna.Trial) -> float:
            fold_scores = []
            for fold_train, fold_val in splits:
                X_fit, y_fit = resample(X_train.iloc[fold_train], y_train[fold_train])
                model = factory(trial)
                model.fit(X_fit, y_fit)
                fold_scores.append(self._primary_score(model, X_train.iloc[fold_val], y_train[fold_val], is_classification))
            return float(np.mean(fold_scores))

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False, catch=(Exception,))
        if study.best_trial.value is None:
            raise RuntimeError("No successful Optuna trials")
        best_model = factory(study.best_trial)
        X_fit, y_fit = resample(X_train, y_train)
        best_model.fit(X_fit, y_fit)
        return best_model, study.best_params, float(study.best_trial.value)

    def _primary_score(self, model: Any, X: pd.DataFrame, y: pd.Series | np.ndarray, is_classification: bool) -> float:
        predictions = model.predict(X)
        if is_classification:
            average = "binary" if len(np.unique(y)) == 2 else "weighted"
            return float(f1_score(y, predictions, average=average, zero_division=0))
        return float(r2_score(y, predictions))

    def _score(self, model: Any, X_train: pd.DataFrame, y_train: Any, X_val: pd.DataFrame, y_val: Any, is_classification: bool) -> dict[str, float]:
        train_score = self._primary_score(model, X_train, y_train, is_classification)
        validation_score = self._primary_score(model, X_val, y_val, is_classification)
        predictions = model.predict(X_val)
        if is_classification:
            metrics = {
                "train_score": train_score,
                "validation_score": validation_score,
                "f1": validation_score,
                "accuracy": float(accuracy_score(y_val, predictions)),
            }
            if hasattr(model, "predict_proba") and len(np.unique(y_val)) == 2:
                metrics["roc_auc"] = float(roc_auc_score(y_val, model.predict_proba(X_val)[:, 1]))
            return metrics
        return {
            "train_score": train_score,
            "validation_score": validation_score,
            "r2": validation_score,
            "mae": float(mean_absolute_error(y_val, predictions)),
            "rmse": float(np.sqrt(mean_squared_error(y_val, predictions))),
        }

    def _feature_importances(self, model: Any, feature_names: list[str]) -> list[dict[str, Any]]:
        if hasattr(model, "feature_importances_"):
            values = model.feature_importances_
        elif hasattr(model, "coef_"):
            values = np.ravel(np.abs(model.coef_))
        else:
            values = np.zeros(len(feature_names))
        pairs = [{"feature": name, "importance": float(value)} for name, value in zip(feature_names, values)]
        return sorted(pairs, key=lambda item: item["importance"], reverse=True)

    def _build_shap(self, model: Any, X_train: pd.DataFrame) -> tuple[Any | None, Any | None]:
        if shap is None:
            return None, None
        background = X_train.sample(min(len(X_train), 100), random_state=42)
        try:
            if hasattr(model, "feature_importances_"):
                return shap.TreeExplainer(model), background
            if hasattr(model, "coef_"):
                return shap.LinearExplainer(model, background), background
        except Exception:
            return None, background
        return None, background

    def _confidence_projection(self, model: Any, X_val: pd.DataFrame, is_classification: bool) -> list[dict[str, float]]:
        if not is_classification or not hasattr(model, "predict_proba") or len(X_val) < 5:
            return []
        try:
            from sklearn.manifold import TSNE
        except Exception:
            return []
        sample = X_val.sample(min(len(X_val), 500), random_state=42)
        perplexity = max(2, min(30, len(sample) // 3))
        coords = TSNE(n_components=2, random_state=42, init="random", learning_rate="auto", perplexity=perplexity).fit_transform(sample)
        confidence = model.predict_proba(sample).max(axis=1)
        return [{"x": float(x), "y": float(y), "confidence": float(c)} for (x, y), c in zip(coords, confidence)]
