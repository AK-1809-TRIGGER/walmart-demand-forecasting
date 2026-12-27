"""Legacy entry point: run Prophet on the same holdout as the common baselines."""
if __package__:
    from .forecasting import main
else:
    from forecasting import main

if __name__ == "__main__":
    main(default_models=("mean_train", "naive_last", "seasonal_naive_52", "prophet"))
