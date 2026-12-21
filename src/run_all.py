"""Re-run the whole analysis and write every result to outputs/.

Run from the repository root:  python -m src.run_all

1. compare_models: 5-fold CV of three models on the training set
2. threshold:      choose model and threshold by CV, evaluate once on test
3. explain:        SHAP values for the final model
"""

import warnings

from src import compare_models, explain, threshold


def main():
    warnings.filterwarnings("ignore", category=FutureWarning)
    for step in (compare_models, threshold, explain):
        print(f"\n===== {step.__name__.split('.')[-1]} =====")
        step.main()


if __name__ == "__main__":
    main()
