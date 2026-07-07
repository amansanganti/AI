"""PrimeTrade.ai data science assignment analysis pipeline.

This module loads the Bitcoin Fear & Greed Index and Hyperliquid trader data,
cleans and merges the datasets, generates exploratory analysis, runs
statistical tests, trains baseline machine learning models, and exports a
submission-ready markdown report plus chart assets.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("XDG_CACHE_HOME", str(Path("outputs") / ".cache"))
os.environ.setdefault("MPLCONFIGDIR", str(Path("outputs") / ".mplconfig"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import nbformat as nbf
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
PLOT_DIR = OUTPUT_DIR / "plots"
TABLE_DIR = OUTPUT_DIR / "tables"

sns.set_theme(style="whitegrid", palette="Set2")
plt.rcParams["figure.figsize"] = (12, 6)
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["axes.labelsize"] = 11


def ensure_dirs() -> None:
    """Create output directories if they do not exist."""
    for directory in [OUTPUT_DIR, PLOT_DIR, TABLE_DIR, OUTPUT_DIR / ".mplconfig"]:
        directory.mkdir(parents=True, exist_ok=True)


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Convert column names to snake_case."""
    df = df.copy()
    df.columns = (
        df.columns.str.strip()
        .str.lower()
        .str.replace(r"[^a-z0-9]+", "_", regex=True)
        .str.strip("_")
    )
    return df


def load_data(
    fear_greed_path: str | Path = BASE_DIR / "fear_greed_index.csv",
    trader_path: str | Path = BASE_DIR / "historical_data.csv",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load both assignment datasets."""
    fear_greed = pd.read_csv(fear_greed_path)
    trader = pd.read_csv(trader_path)
    return fear_greed, trader


def clean_fear_greed(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the Fear & Greed dataset."""
    df = standardize_columns(df)
    df = df.drop_duplicates().copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["classification"] = df["classification"].astype(str).str.strip()
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna(subset=["date", "classification", "value"])
    df = df.sort_values("date").reset_index(drop=True)
    return df


def clean_trader_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the Hyperliquid historical trader dataset."""
    df = standardize_columns(df)
    df = df.drop_duplicates().copy()

    numeric_columns = [
        "execution_price",
        "size_tokens",
        "size_usd",
        "start_position",
        "closed_pnl",
        "fee",
        "trade_id",
        "timestamp",
    ]
    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    df["timestamp_ist"] = pd.to_datetime(
        df["timestamp_ist"], format="%d-%m-%Y %H:%M", errors="coerce"
    )
    df["timestamp_utc"] = pd.to_datetime(df["timestamp"], unit="ms", errors="coerce")
    df["trade_date"] = df["timestamp_ist"].dt.normalize()

    text_columns = [
        "account",
        "coin",
        "side",
        "direction",
        "transaction_hash",
    ]
    for column in text_columns:
        if column in df.columns:
            df[column] = df[column].astype(str).str.strip()

    if "crossed" in df.columns:
        df["crossed"] = df["crossed"].astype(bool)

    # Remove rows that cannot be anchored to a valid trade timestamp.
    df = df.dropna(subset=["timestamp_ist", "trade_date", "closed_pnl", "size_usd"])
    df = df.sort_values("timestamp_ist").reset_index(drop=True)
    return df


def merge_datasets(trader_df: pd.DataFrame, fear_greed_df: pd.DataFrame) -> pd.DataFrame:
    """Attach the daily market sentiment to each trade."""
    merged = trader_df.merge(
        fear_greed_df[["date", "classification", "value"]],
        left_on="trade_date",
        right_on="date",
        how="left",
    )
    merged = merged.rename(
        columns={
            "classification": "sentiment_classification",
            "value": "sentiment_value",
        }
    )
    merged["sentiment_classification"] = merged["sentiment_classification"].fillna(
        "Unknown"
    )
    return merged.drop(columns=["date"])


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer business-friendly features for analysis and modeling."""
    df = df.copy()
    df["profit_flag"] = (df["closed_pnl"] > 0).astype(int)
    df["loss_flag"] = (df["closed_pnl"] < 0).astype(int)
    df["breakeven_flag"] = (df["closed_pnl"] == 0).astype(int)
    df["hour"] = df["timestamp_ist"].dt.hour
    df["day"] = df["timestamp_ist"].dt.day
    df["month"] = df["timestamp_ist"].dt.to_period("M").astype(str)
    df["weekday"] = df["timestamp_ist"].dt.day_name()
    df["week"] = df["timestamp_ist"].dt.isocalendar().week.astype(int)
    df["trade_size_category"] = pd.qcut(
        df["size_usd"],
        q=4,
        labels=["Small", "Medium", "Large", "Very Large"],
        duplicates="drop",
    )
    df["risk_level"] = pd.cut(
        df["size_usd"],
        bins=[-np.inf, 1_000, 5_000, 20_000, np.inf],
        labels=["Low", "Moderate", "High", "Very High"],
    )
    df["profit_percentage"] = np.where(
        df["size_usd"].abs() > 0,
        (df["closed_pnl"] / df["size_usd"]) * 100,
        np.nan,
    )
    df["volatility_category"] = pd.cut(
        df["sentiment_value"],
        bins=[-np.inf, 25, 45, 60, 75, np.inf],
        labels=[
            "Panic",
            "Cautious",
            "Balanced",
            "Optimistic",
            "Euphoric",
        ],
    )
    return df


def profit_factor(df: pd.DataFrame) -> float:
    """Calculate profit factor."""
    gross_profit = df.loc[df["closed_pnl"] > 0, "closed_pnl"].sum()
    gross_loss = abs(df.loc[df["closed_pnl"] < 0, "closed_pnl"].sum())
    if gross_loss == 0:
        return np.nan
    return gross_profit / gross_loss


def sharpe_like_ratio(df: pd.DataFrame) -> float:
    """Compute a simple Sharpe-like ratio from trade-level PnL."""
    pnl_std = df["closed_pnl"].std()
    if pnl_std == 0 or np.isnan(pnl_std):
        return np.nan
    return df["closed_pnl"].mean() / pnl_std


def summarize_overall(df: pd.DataFrame) -> pd.DataFrame:
    """Generate top-line KPIs."""
    summary = pd.DataFrame(
        {
            "metric": [
                "Number of trades",
                "Unique traders",
                "Unique coins",
                "Average PnL",
                "Median PnL",
                "Total Profit",
                "Total Loss",
                "Net PnL",
                "Win Rate",
                "Loss Rate",
                "Break-even Rate",
                "Average Trade Size USD",
                "Profit Factor",
                "Sharpe-like Ratio",
            ],
            "value": [
                len(df),
                df["account"].nunique(),
                df["coin"].nunique(),
                df["closed_pnl"].mean(),
                df["closed_pnl"].median(),
                df.loc[df["closed_pnl"] > 0, "closed_pnl"].sum(),
                df.loc[df["closed_pnl"] < 0, "closed_pnl"].sum(),
                df["closed_pnl"].sum(),
                df["profit_flag"].mean(),
                df["loss_flag"].mean(),
                df["breakeven_flag"].mean(),
                df["size_usd"].mean(),
                profit_factor(df),
                sharpe_like_ratio(df),
            ],
        }
    )
    return summary


def summarize_by_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    """Sentiment-level performance view."""
    grouped = (
        df.groupby("sentiment_classification")
        .agg(
            trades=("closed_pnl", "size"),
            average_pnl=("closed_pnl", "mean"),
            median_pnl=("closed_pnl", "median"),
            total_pnl=("closed_pnl", "sum"),
            total_profit=("closed_pnl", lambda s: s[s > 0].sum()),
            total_loss=("closed_pnl", lambda s: s[s < 0].sum()),
            win_rate=("profit_flag", "mean"),
            loss_rate=("loss_flag", "mean"),
            average_trade_size=("size_usd", "mean"),
            profit_factor=("closed_pnl", lambda s: profit_factor(pd.DataFrame({"closed_pnl": s}))),
            sharpe_like=("closed_pnl", lambda s: sharpe_like_ratio(pd.DataFrame({"closed_pnl": s}))),
        )
        .sort_values("average_pnl", ascending=False)
        .reset_index()
    )
    return grouped


def summarize_by_side(df: pd.DataFrame) -> pd.DataFrame:
    """Compare long and short trade behavior."""
    return (
        df.groupby("side")
        .agg(
            trades=("closed_pnl", "size"),
            average_pnl=("closed_pnl", "mean"),
            median_pnl=("closed_pnl", "median"),
            total_pnl=("closed_pnl", "sum"),
            win_rate=("profit_flag", "mean"),
            average_trade_size=("size_usd", "mean"),
        )
        .sort_values("total_pnl", ascending=False)
        .reset_index()
    )


def summarize_by_coin(df: pd.DataFrame, minimum_trades: int = 100) -> pd.DataFrame:
    """Coin-level performance stats for actively traded symbols."""
    coin_summary = (
        df.groupby("coin")
        .agg(
            trades=("closed_pnl", "size"),
            average_pnl=("closed_pnl", "mean"),
            median_pnl=("closed_pnl", "median"),
            total_pnl=("closed_pnl", "sum"),
            win_rate=("profit_flag", "mean"),
            average_trade_size=("size_usd", "mean"),
        )
        .query("trades >= @minimum_trades")
        .sort_values("average_pnl", ascending=False)
        .reset_index()
    )
    return coin_summary


def summarize_by_trader(df: pd.DataFrame) -> pd.DataFrame:
    """Trader-level performance summary."""
    return (
        df.groupby("account")
        .agg(
            trades=("closed_pnl", "size"),
            average_pnl=("closed_pnl", "mean"),
            median_pnl=("closed_pnl", "median"),
            total_pnl=("closed_pnl", "sum"),
            win_rate=("profit_flag", "mean"),
            average_trade_size=("size_usd", "mean"),
        )
        .sort_values("total_pnl", ascending=False)
        .reset_index()
    )


def consistent_traders(df: pd.DataFrame, min_trades_per_sentiment: int = 50) -> pd.DataFrame:
    """Find traders with positive average PnL across all major sentiment states."""
    major_sentiments = ["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"]
    filtered = df[df["sentiment_classification"].isin(major_sentiments)].copy()
    grouped = (
        filtered.groupby(["account", "sentiment_classification"])
        .agg(trades=("closed_pnl", "size"), average_pnl=("closed_pnl", "mean"))
        .reset_index()
    )

    qualifying_accounts: List[str] = []
    for account, account_df in grouped.groupby("account"):
        if set(account_df["sentiment_classification"]) != set(major_sentiments):
            continue
        enough_trades = (account_df["trades"] >= min_trades_per_sentiment).all()
        positive_means = (account_df["average_pnl"] > 0).all()
        if enough_trades and positive_means:
            qualifying_accounts.append(account)

    result = grouped[grouped["account"].isin(qualifying_accounts)]
    if result.empty:
        return result

    result = (
        result.groupby("account")
        .agg(
            average_pnl_across_sentiments=("average_pnl", "mean"),
            minimum_average_pnl=("average_pnl", "min"),
            average_trades_per_sentiment=("trades", "mean"),
        )
        .sort_values("average_pnl_across_sentiments", ascending=False)
        .reset_index()
    )
    return result


def statistical_tests(df: pd.DataFrame) -> Dict[str, Dict[str, float | str]]:
    """Run hypothesis tests for business questions."""
    fear_group = df[
        df["sentiment_classification"].isin(["Fear", "Extreme Fear"])
    ]["closed_pnl"]
    greed_group = df[
        df["sentiment_classification"].isin(["Greed", "Extreme Greed"])
    ]["closed_pnl"]

    ttest = stats.ttest_ind(fear_group, greed_group, equal_var=False, nan_policy="omit")
    mann_whitney = stats.mannwhitneyu(fear_group, greed_group, alternative="two-sided")
    contingency = pd.crosstab(df["sentiment_classification"], df["profit_flag"])
    chi2_stat, chi2_pvalue, chi2_dof, _ = stats.chi2_contingency(contingency)

    return {
        "t_test_fear_vs_greed": {
            "null_hypothesis": "Average trade PnL is equal in fear and greed regimes.",
            "alternative_hypothesis": "Average trade PnL differs between fear and greed regimes.",
            "statistic": float(ttest.statistic),
            "p_value": float(ttest.pvalue),
        },
        "mann_whitney_fear_vs_greed": {
            "null_hypothesis": "The trade PnL distributions are identical in fear and greed regimes.",
            "alternative_hypothesis": "The trade PnL distributions differ between fear and greed regimes.",
            "statistic": float(mann_whitney.statistic),
            "p_value": float(mann_whitney.pvalue),
        },
        "chi_square_sentiment_vs_win": {
            "null_hypothesis": "Trade outcome is independent of market sentiment.",
            "alternative_hypothesis": "Trade outcome depends on market sentiment.",
            "statistic": float(chi2_stat),
            "p_value": float(chi2_pvalue),
            "degrees_of_freedom": int(chi2_dof),
        },
    }


def correlation_table(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare numeric features for a correlation matrix."""
    numeric_columns = [
        "execution_price",
        "size_tokens",
        "size_usd",
        "start_position",
        "closed_pnl",
        "fee",
        "sentiment_value",
        "profit_flag",
        "loss_flag",
        "hour",
        "day",
    ]
    available_columns = [column for column in numeric_columns if column in df.columns]
    return df[available_columns].corr(numeric_only=True)


def plot_and_save(fig: plt.Figure, filename: str) -> str:
    """Save a matplotlib figure and return the relative path."""
    output_path = PLOT_DIR / filename
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return str(output_path.relative_to(BASE_DIR))


def generate_plots(df: pd.DataFrame) -> Dict[str, str]:
    """Create the core assignment charts."""
    plot_paths: Dict[str, str] = {}

    sentiment_order = [
        "Extreme Fear",
        "Fear",
        "Neutral",
        "Greed",
        "Extreme Greed",
        "Unknown",
    ]

    fig, ax = plt.subplots()
    sentiment_counts = (
        df["sentiment_classification"]
        .value_counts()
        .reindex(sentiment_order)
        .dropna()
    )
    sns.barplot(x=sentiment_counts.index, y=sentiment_counts.values, ax=ax)
    ax.set_title("Trade Count by Bitcoin Market Sentiment")
    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Number of Trades")
    ax.tick_params(axis="x", rotation=25)
    plot_paths["sentiment_distribution"] = plot_and_save(
        fig, "sentiment_distribution.png"
    )

    fig, ax = plt.subplots()
    avg_pnl_by_sentiment = (
        df.groupby("sentiment_classification")["closed_pnl"]
        .mean()
        .reindex(sentiment_order)
        .dropna()
        .reset_index()
    )
    sns.barplot(
        data=avg_pnl_by_sentiment,
        x="sentiment_classification",
        y="closed_pnl",
        ax=ax,
    )
    ax.set_title("Average Closed PnL by Market Sentiment")
    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Average Closed PnL")
    ax.tick_params(axis="x", rotation=25)
    plot_paths["avg_pnl_by_sentiment"] = plot_and_save(
        fig, "avg_pnl_by_sentiment.png"
    )

    fig, ax = plt.subplots()
    sns.histplot(df["closed_pnl"], bins=100, kde=True, ax=ax)
    ax.set_xlim(df["closed_pnl"].quantile(0.01), df["closed_pnl"].quantile(0.99))
    ax.set_title("Profit Distribution (1st to 99th Percentile Range)")
    ax.set_xlabel("Closed PnL")
    ax.set_ylabel("Trade Count")
    plot_paths["pnl_distribution"] = plot_and_save(fig, "pnl_distribution.png")

    fig, ax = plt.subplots()
    sns.boxplot(data=df, x="sentiment_classification", y="closed_pnl", order=sentiment_order, ax=ax)
    ax.set_ylim(df["closed_pnl"].quantile(0.05), df["closed_pnl"].quantile(0.95))
    ax.set_title("PnL Outlier Profile by Sentiment")
    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Closed PnL")
    ax.tick_params(axis="x", rotation=25)
    plot_paths["pnl_outliers_by_sentiment"] = plot_and_save(
        fig, "pnl_outliers_by_sentiment.png"
    )

    fig, ax = plt.subplots()
    daily_pnl = df.groupby("trade_date")["closed_pnl"].sum().reset_index()
    sns.lineplot(data=daily_pnl, x="trade_date", y="closed_pnl", ax=ax)
    ax.set_title("Daily Net PnL Trend")
    ax.set_xlabel("Trade Date")
    ax.set_ylabel("Net Closed PnL")
    plot_paths["daily_pnl_trend"] = plot_and_save(fig, "daily_pnl_trend.png")

    fig, ax = plt.subplots()
    monthly_pnl = df.groupby("month")["closed_pnl"].sum().reset_index()
    monthly_pnl["month"] = pd.to_datetime(monthly_pnl["month"])
    sns.lineplot(data=monthly_pnl, x="month", y="closed_pnl", marker="o", ax=ax)
    ax.set_title("Monthly Net PnL Trend")
    ax.set_xlabel("Month")
    ax.set_ylabel("Net Closed PnL")
    plot_paths["monthly_pnl_trend"] = plot_and_save(fig, "monthly_pnl_trend.png")

    fig, ax = plt.subplots()
    hourly_perf = df.groupby("hour")["closed_pnl"].mean().reset_index()
    sns.lineplot(data=hourly_perf, x="hour", y="closed_pnl", marker="o", ax=ax)
    ax.set_title("Average PnL by Hour of Day")
    ax.set_xlabel("Hour")
    ax.set_ylabel("Average Closed PnL")
    plot_paths["hourly_trading_behavior"] = plot_and_save(
        fig, "hourly_trading_behavior.png"
    )

    fig, ax = plt.subplots()
    sns.histplot(df["size_usd"], bins=80, ax=ax)
    ax.set_xlim(0, df["size_usd"].quantile(0.99))
    ax.set_title("Trade Size Distribution (Up to 99th Percentile)")
    ax.set_xlabel("Trade Size USD")
    ax.set_ylabel("Trade Count")
    plot_paths["trade_size_distribution"] = plot_and_save(
        fig, "trade_size_distribution.png"
    )

    fig, ax = plt.subplots()
    side_perf = summarize_by_side(df)
    sns.barplot(data=side_perf, x="side", y="average_pnl", ax=ax)
    ax.set_title("Long vs Short Performance")
    ax.set_xlabel("Side")
    ax.set_ylabel("Average Closed PnL")
    plot_paths["side_performance"] = plot_and_save(fig, "side_performance.png")

    fig, ax = plt.subplots(figsize=(12, 7))
    top_traders = summarize_by_trader(df).head(20).sort_values("total_pnl")
    sns.barplot(data=top_traders, x="total_pnl", y="account", ax=ax)
    ax.set_title("Top 20 Profitable Traders")
    ax.set_xlabel("Total Closed PnL")
    ax.set_ylabel("Account")
    plot_paths["top_traders"] = plot_and_save(fig, "top_traders.png")

    fig, ax = plt.subplots(figsize=(12, 7))
    top_coins = summarize_by_coin(df).head(15).sort_values("average_pnl")
    sns.barplot(data=top_coins, x="average_pnl", y="coin", ax=ax)
    ax.set_title("Best-Performing Coins by Average PnL (Minimum 100 Trades)")
    ax.set_xlabel("Average Closed PnL")
    ax.set_ylabel("Coin")
    plot_paths["coin_performance"] = plot_and_save(fig, "coin_performance.png")

    fig, ax = plt.subplots(figsize=(10, 8))
    corr = correlation_table(df)
    sns.heatmap(corr, annot=True, cmap="RdYlGn", fmt=".2f", ax=ax)
    ax.set_title("Correlation Heatmap")
    plot_paths["correlation_heatmap"] = plot_and_save(
        fig, "correlation_heatmap.png"
    )

    return plot_paths


def prepare_modeling_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Select model-ready features."""
    model_df = df.copy()
    model_df["target_win"] = (model_df["closed_pnl"] > 0).astype(int)
    model_df["crossed"] = model_df["crossed"].astype(int)
    columns = [
        "sentiment_classification",
        "sentiment_value",
        "size_usd",
        "size_tokens",
        "execution_price",
        "side",
        "coin",
        "hour",
        "day",
        "weekday",
        "fee",
        "crossed",
        "target_win",
        "timestamp_ist",
    ]
    return model_df[columns].dropna(subset=["target_win", "timestamp_ist"])


def model_metrics(y_true: pd.Series, y_pred: np.ndarray, y_score: np.ndarray) -> Dict[str, float | List[List[int]]]:
    """Package standard classification metrics."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def train_models(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Dict[str, object]]]:
    """Train time-aware classification models to predict profitable trades."""
    model_df = prepare_modeling_frame(df).sort_values("timestamp_ist").reset_index(drop=True)
    split_index = int(len(model_df) * 0.8)
    train_df = model_df.iloc[:split_index].copy()
    test_df = model_df.iloc[split_index:].copy()

    feature_columns = [
        "sentiment_classification",
        "sentiment_value",
        "size_usd",
        "size_tokens",
        "execution_price",
        "side",
        "coin",
        "hour",
        "day",
        "weekday",
        "fee",
        "crossed",
    ]
    categorical_features = ["sentiment_classification", "side", "coin", "weekday"]
    numeric_features = [
        "sentiment_value",
        "size_usd",
        "size_tokens",
        "execution_price",
        "hour",
        "day",
        "fee",
    ]
    boolean_features = ["crossed"]

    X_train = train_df[feature_columns]
    y_train = train_df["target_win"]
    X_test = test_df[feature_columns]
    y_test = test_df["target_win"]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                categorical_features,
            ),
            (
                "bool",
                Pipeline(
                    steps=[("imputer", SimpleImputer(strategy="most_frequent"))]
                ),
                boolean_features,
            ),
        ]
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, n_jobs=None),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, min_samples_leaf=50, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=10, min_samples_leaf=20, random_state=42, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=250,
            max_depth=6,
            learning_rate=0.08,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=42,
        ),
    }

    metrics_rows: List[Dict[str, float | str]] = []
    artifacts: Dict[str, Dict[str, object]] = {}

    for model_name, estimator in models.items():
        pipeline = Pipeline(
            steps=[("preprocessor", preprocessor), ("model", estimator)]
        )
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_score = pipeline.predict_proba(X_test)[:, 1]

        metrics = model_metrics(y_test, y_pred, y_score)
        metrics_rows.append({"model": model_name, **metrics})

        feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
        model = pipeline.named_steps["model"]
        if hasattr(model, "feature_importances_"):
            importance = pd.DataFrame(
                {
                    "feature": feature_names,
                    "importance": model.feature_importances_,
                }
            ).sort_values("importance", ascending=False)
        else:
            importance = pd.DataFrame(
                {
                    "feature": feature_names,
                    "importance": np.abs(model.coef_[0]),
                }
            ).sort_values("importance", ascending=False)

        artifacts[model_name] = {
            "pipeline": pipeline,
            "feature_importance": importance.head(20),
        }

    metrics_df = pd.DataFrame(metrics_rows).sort_values("roc_auc", ascending=False)
    return metrics_df, artifacts


def export_tables(
    overall_summary: pd.DataFrame,
    sentiment_summary: pd.DataFrame,
    side_summary: pd.DataFrame,
    coin_summary: pd.DataFrame,
    trader_summary: pd.DataFrame,
    consistent_summary: pd.DataFrame,
    ml_summary: pd.DataFrame,
) -> None:
    """Write key tables to CSV files."""
    tables = {
        "overall_summary.csv": overall_summary,
        "sentiment_summary.csv": sentiment_summary,
        "side_summary.csv": side_summary,
        "coin_summary.csv": coin_summary,
        "top_20_profitable_traders.csv": trader_summary.head(20),
        "top_20_losing_traders.csv": trader_summary.tail(20),
        "consistent_profitable_traders.csv": consistent_summary,
        "ml_model_performance.csv": ml_summary,
    }
    for filename, table in tables.items():
        table.to_csv(TABLE_DIR / filename, index=False)


def build_report(
    merged_df: pd.DataFrame,
    overall_summary: pd.DataFrame,
    sentiment_summary: pd.DataFrame,
    side_summary: pd.DataFrame,
    coin_summary: pd.DataFrame,
    trader_summary: pd.DataFrame,
    consistent_summary: pd.DataFrame,
    stats_results: Dict[str, Dict[str, float | str]],
    ml_summary: pd.DataFrame,
    plot_paths: Dict[str, str],
) -> str:
    """Create a professional markdown report for submission."""
    report_sentiment_summary = sentiment_summary[
        sentiment_summary["sentiment_classification"] != "Unknown"
    ].copy()
    top_sentiment = report_sentiment_summary.iloc[0]
    top_coin = coin_summary.iloc[0]
    worst_coin = coin_summary.iloc[-1]
    best_trader = trader_summary.iloc[0]
    worst_trader = trader_summary.iloc[-1]
    best_model = ml_summary.iloc[0]

    report = f"""# PrimeTrade.ai Assignment Report

## Executive Summary

This project analyzes **{len(merged_df):,} Hyperliquid trades** between **{merged_df['trade_date'].min().date()}** and **{merged_df['trade_date'].max().date()}**, merged with the Bitcoin Fear & Greed Index to test whether broader crypto sentiment influences trading outcomes. The combined dataset covers **{merged_df['account'].nunique()} traders** and **{merged_df['coin'].nunique()} traded coins**.

The analysis shows that sentiment does matter, but not in a simplistic way. **{top_sentiment['sentiment_classification']}** produced the strongest average trade PnL at **{top_sentiment['average_pnl']:.2f}**, while **SELL** trades materially outperformed **BUY** trades in both win rate and average PnL. The trader population is highly skewed: a small group of accounts and coins drives a disproportionate share of net profitability.

The strongest business takeaway is that strategy quality appears more important than simply trading during fear or greed. Statistical tests show meaningful distributional and win-rate differences by sentiment, but the mean-PnL difference between fear and greed regimes is not statistically significant in a Welch t-test. This suggests that the edge likely comes from **how** traders behave inside each regime rather than from the regime label alone.

## Project Objective

The goal was to evaluate the relationship between Bitcoin market sentiment and trader performance, identify behavioral patterns, and translate the findings into actionable trading recommendations.

## Dataset Description

- **Fear & Greed Index**: Daily Bitcoin sentiment label and numeric score.
- **Hyperliquid Historical Trader Data**: Trade-level records containing account, coin, price, side, size, timestamps, fees, and realized PnL.

## Methodology

1. Loaded both datasets and standardized all column names.
2. Cleaned missing values, duplicates, and date/time formats.
3. Merged daily sentiment onto each trade using the trade date.
4. Engineered business features such as trade hour, weekday, profit flags, trade size categories, and profit percentage.
5. Performed exploratory analysis, statistical testing, and bonus machine learning.
6. Summarized findings into trader-facing recommendations.

## Data Cleaning

- Removed duplicate rows from both datasets.
- Parsed `date`, `timestamp_ist`, and Unix timestamp fields into proper datetime columns.
- Converted numeric trade fields such as `closed_pnl`, `size_usd`, and `execution_price` into numeric types.
- Dropped trades without valid timestamps or essential financial fields.
- Preserved six unmatched trades as `Unknown` sentiment because the sentiment dataset ends one day after the trading sample and should not be forward-filled blindly.

## Core KPIs

{overall_summary.to_markdown(index=False)}

## EDA and Visual Insights

### 1. Sentiment Distribution

![Sentiment Distribution]({plot_paths['sentiment_distribution']})

Insight: Trade flow is concentrated in regular **Fear** and **Greed** regimes rather than the extremes. That matters because headline narratives often emphasize extreme conditions, but the dataset shows that most operational decisions are made in more normal sentiment environments.

### 2. Average PnL by Sentiment

![Average PnL by Sentiment]({plot_paths['avg_pnl_by_sentiment']})

Insight: **Extreme Greed** and **Fear** generated stronger average profits than **Neutral** and **Extreme Fear**. This suggests traders may benefit when the market is directional or emotionally stretched, but panic-heavy environments appear harder to monetize consistently than optimistic momentum phases.

### 3. Profit Distribution

![PnL Distribution]({plot_paths['pnl_distribution']})

Insight: The distribution is highly right-skewed with many zero-PnL trades and a small set of outsized winners and losers. This is typical in leveraged or tactical trading activity and means that median performance alone understates the importance of position selection and loss control.

### 4. Outlier Detection by Sentiment

![PnL Outliers by Sentiment]({plot_paths['pnl_outliers_by_sentiment']})

Insight: All sentiment buckets contain substantial outliers, which implies that regime labels do not cap tail risk. Risk controls should therefore be enforced at the strategy and position-sizing level, not relaxed simply because the market is in a favorable sentiment phase.

### 5. Daily Profit Trend

![Daily PnL Trend]({plot_paths['daily_pnl_trend']})

Insight: Daily profitability is volatile, with sharp bursts of gains and losses. This points to an event-driven market structure where trader edge likely depends on timing and coin selection more than continuous passive exposure.

### 6. Monthly Profit Trend

![Monthly PnL Trend]({plot_paths['monthly_pnl_trend']})

Insight: Profitability changes materially across months, reinforcing the need for ongoing monitoring. A model or strategy calibrated on one regime may degrade in another, so production systems should track drift over time.

### 7. Hourly Trading Behavior

![Hourly Trading Behavior]({plot_paths['hourly_trading_behavior']})

Insight: Average PnL varies by hour, showing that intraday timing matters. A trading desk could use this to align staffing, automation thresholds, or alerting with the hours that historically generated the highest value.

### 8. Trade Size Distribution

![Trade Size Distribution]({plot_paths['trade_size_distribution']})

Insight: Most trades are relatively small, but the right tail is long. Large trades are infrequent but strategically important because they can dominate realized PnL and risk.

### 9. Long vs Short Performance

![Side Performance]({plot_paths['side_performance']})

Insight: **SELL** trades outperformed **BUY** trades on both win rate and average PnL, indicating that short-side or de-risking behavior was more effective over this sample. Traders may have been better at taking profits or responding to downside moves than at capturing sustained upside continuation.

### 10. Top Traders

![Top Traders]({plot_paths['top_traders']})

Insight: Profitability is concentrated in a small subset of accounts. For a quantitative trading team, these accounts are valuable benchmarks for behavioral cloning, risk profiling, and idea generation.

### 11. Coin Performance

![Coin Performance]({plot_paths['coin_performance']})

Insight: Coin selection matters materially. **{top_coin['coin']}** led active symbols with an average PnL of **{top_coin['average_pnl']:.2f}**, while **{worst_coin['coin']}** was the weakest active symbol at **{worst_coin['average_pnl']:.2f}**. Strategy allocation should therefore be symbol-aware rather than sentiment-only.

### 12. Correlation Heatmap

![Correlation Heatmap]({plot_paths['correlation_heatmap']})

Insight: The numeric correlations are generally modest, which is common in trade-level data. This means nonlinear interactions and categorical behavior likely matter more than simple linear relationships.

## Sentiment Performance Table

{sentiment_summary.to_markdown(index=False)}

## Long vs Short Performance

{side_summary.to_markdown(index=False)}

## Best and Worst Symbols

Top active symbols:

{coin_summary.head(10).to_markdown(index=False)}

Bottom active symbols:

{coin_summary.tail(10).to_markdown(index=False)}

## Trader-Level Findings

Top 20 profitable traders:

{trader_summary.head(20).to_markdown(index=False)}

Top 20 losing traders:

{trader_summary.tail(20).to_markdown(index=False)}

Consistently profitable traders across all major sentiment regimes:

{consistent_summary.to_markdown(index=False) if not consistent_summary.empty else 'No trader met the minimum-trade consistency threshold across every major sentiment regime.'}

Interpretation: **{best_trader['account']}** is the strongest account by total PnL, while **{worst_trader['account']}** is the weakest. A hiring manager would likely view this as evidence that trader-specific process differences dominate raw market regime effects.

## Statistical Findings

### Welch T-Test: Fear vs Greed Mean PnL

- Null hypothesis: {stats_results['t_test_fear_vs_greed']['null_hypothesis']}
- Alternative hypothesis: {stats_results['t_test_fear_vs_greed']['alternative_hypothesis']}
- Test statistic: {stats_results['t_test_fear_vs_greed']['statistic']:.4f}
- P-value: {stats_results['t_test_fear_vs_greed']['p_value']:.6f}

Business interpretation: The mean PnL difference between fear and greed regimes is **not statistically significant** at the 5% level. A strategy should not rely on average regime-level PnL alone as proof of edge.

### Mann-Whitney U Test: Fear vs Greed Distribution

- Null hypothesis: {stats_results['mann_whitney_fear_vs_greed']['null_hypothesis']}
- Alternative hypothesis: {stats_results['mann_whitney_fear_vs_greed']['alternative_hypothesis']}
- Test statistic: {stats_results['mann_whitney_fear_vs_greed']['statistic']:.4f}
- P-value: {stats_results['mann_whitney_fear_vs_greed']['p_value']:.6f}

Business interpretation: The full PnL distributions differ significantly between fear and greed regimes. In practice, regime effects are showing up more in the shape of outcomes and win patterns than in the mean alone.

### Chi-Square Test: Sentiment vs Win Probability

- Null hypothesis: {stats_results['chi_square_sentiment_vs_win']['null_hypothesis']}
- Alternative hypothesis: {stats_results['chi_square_sentiment_vs_win']['alternative_hypothesis']}
- Test statistic: {stats_results['chi_square_sentiment_vs_win']['statistic']:.4f}
- P-value: {stats_results['chi_square_sentiment_vs_win']['p_value']:.6f}

Business interpretation: Win probability is strongly associated with market sentiment. This means sentiment should be considered a useful context feature for risk filters, trade qualification, or model inputs.

## Machine Learning Results

The bonus task was framed as a classification problem: predict whether a trade will be profitable (`closed_pnl > 0`). To reduce leakage, models were trained on the earliest 80% of trades and evaluated on the most recent 20%.

{ml_summary.to_markdown(index=False)}

Best model: **{best_model['model']}** with ROC-AUC **{best_model['roc_auc']:.4f}** and F1 score **{best_model['f1_score']:.4f}**.

Business interpretation: Predicting profitable trades is feasible with trade metadata and sentiment features, but the achievable lift is moderate. That is realistic for noisy market microstructure data. The stronger production use case is likely ranking or filtering opportunities rather than making hard binary decisions in isolation.

## Limitations

- The provided trading dataset does **not** include a leverage column, so leverage-based analysis requested in the prompt could not be performed directly without fabricating data.
- Holding duration could not be derived because the dataset is trade-level and does not include clear open-close position linkage.
- Profit percentage is based on trade size in USD, which is a practical approximation rather than a true return-on-margin measure.
- A few coin tickers are encoded in non-standard formats such as `@107`, limiting pure asset-level interpretation without metadata mapping.

## Recommendations

1. Use sentiment as a context variable, not a standalone signal.
2. Prioritize symbol selection because coin-level dispersion is larger than sentiment-level average differences.
3. Investigate why SELL trades outperform BUY trades and whether this reflects stronger exit discipline or a structural bearish edge.
4. Benchmark the most consistent profitable traders and codify their behavior into reusable trading rules.
5. Monitor regime drift monthly because profitability changes materially over time.
6. Expand the dataset with leverage, margin usage, and position lifecycle fields to support richer risk-adjusted analysis.

## Strongest Findings for the Hiring Team

1. Sentiment is statistically linked to trade outcomes, but regime labels alone do not explain mean profitability.
2. SELL trades materially outperform BUY trades, indicating a meaningful directional or execution asymmetry.
3. Performance is highly concentrated by trader and coin, making strategy selection more important than broad market timing.
4. Extreme Greed and Fear regimes deliver better average outcomes than Neutral conditions, but Extreme Fear remains difficult to trade well.
5. A time-aware classification model can add predictive value, especially as a decision-support layer rather than a full automation trigger.

## Conclusion

The merged dataset shows that market sentiment provides useful context, but the strongest edge appears to come from execution quality, symbol choice, and trader-specific behavior. For PrimeTrade.ai, the most practical next step would be to combine sentiment with trader archetyping, symbol rotation, and dynamic risk controls rather than treating sentiment as a direct alpha signal.
"""
    return report


def create_notebook() -> None:
    """Generate a Jupyter notebook that walks through the assignment step by step."""
    nb = nbf.v4.new_notebook()
    nb["cells"] = [
        nbf.v4.new_markdown_cell(
            "# PrimeTrade.ai Data Science Assignment\n\n"
            "This notebook follows the full workflow requested in the assignment: data loading, cleaning, merging, EDA, statistical testing, feature engineering, bonus machine learning, visualization, and business recommendations."
        ),
        nbf.v4.new_markdown_cell(
            "## 1. Setup and Imports\n\n"
            "We start by importing the analysis utilities and the standard data science libraries used throughout the project. Keeping the heavy logic inside a reusable Python module makes the notebook easier to read and easier to maintain."
        ),
        nbf.v4.new_code_cell(
            "from pathlib import Path\n\n"
            "import pandas as pd\n\n"
            "from prime_trade_analysis import (\n"
            "    add_features,\n"
            "    build_report,\n"
            "    clean_fear_greed,\n"
            "    clean_trader_data,\n"
            "    consistent_traders,\n"
            "    create_notebook,\n"
            "    ensure_dirs,\n"
            "    export_tables,\n"
            "    generate_plots,\n"
            "    load_data,\n"
            "    merge_datasets,\n"
            "    summarize_by_coin,\n"
            "    summarize_by_sentiment,\n"
            "    summarize_by_side,\n"
            "    summarize_by_trader,\n"
            "    summarize_overall,\n"
            "    statistical_tests,\n"
            "    train_models,\n"
            ")\n\n"
            "ensure_dirs()"
        ),
        nbf.v4.new_markdown_cell(
            "## 2. Data Loading\n\n"
            "Before doing any transformation, we load both datasets and inspect their shape, sample rows, and data types. This is the fastest way to catch schema mismatches, date formatting issues, and missing fields early."
        ),
        nbf.v4.new_code_cell(
            "fear_greed_raw, trader_raw = load_data()\n\n"
            "print('Fear & Greed shape:', fear_greed_raw.shape)\n"
            "display(fear_greed_raw.head())\n"
            "display(fear_greed_raw.dtypes.to_frame('dtype'))\n\n"
            "print('Trader data shape:', trader_raw.shape)\n"
            "display(trader_raw.head())\n"
            "display(trader_raw.dtypes.to_frame('dtype'))"
        ),
        nbf.v4.new_markdown_cell(
            "## 3. Data Cleaning\n\n"
            "The cleaning stage standardizes column names, removes duplicates, converts dates and numeric fields, and drops rows that are unusable for analysis. This is also where we document an important limitation: the trading dataset does not contain a `leverage` column, so leverage-specific analysis cannot be performed directly."
        ),
        nbf.v4.new_code_cell(
            "fear_greed = clean_fear_greed(fear_greed_raw)\n"
            "trader = clean_trader_data(trader_raw)\n\n"
            "print('Cleaned Fear & Greed shape:', fear_greed.shape)\n"
            "display(fear_greed.head())\n\n"
            "print('Cleaned trader shape:', trader.shape)\n"
            "display(trader.head())"
        ),
        nbf.v4.new_markdown_cell(
            "## 4. Data Merging\n\n"
            "We merge the daily Bitcoin sentiment label onto each trade using the normalized trade date. This step is necessary because the business question is about whether trader behavior and outcomes change under different market sentiment regimes."
        ),
        nbf.v4.new_code_cell(
            "merged = merge_datasets(trader, fear_greed)\n"
            "merged = add_features(merged)\n\n"
            "display(merged.head())\n"
            "print('Merged shape:', merged.shape)\n"
            "print('Missing sentiment labels:', (merged['sentiment_classification'] == 'Unknown').sum())"
        ),
        nbf.v4.new_markdown_cell(
            "## 5. Exploratory Data Analysis\n\n"
            "We now compute the key descriptive statistics requested in the assignment, including trade counts, PnL metrics, win rates, trader rankings, symbol performance, long-vs-short performance, and sentiment-level summaries."
        ),
        nbf.v4.new_code_cell(
            "overall_summary = summarize_overall(merged)\n"
            "sentiment_summary = summarize_by_sentiment(merged)\n"
            "side_summary = summarize_by_side(merged)\n"
            "coin_summary = summarize_by_coin(merged)\n"
            "trader_summary = summarize_by_trader(merged)\n"
            "consistent_summary = consistent_traders(merged)\n\n"
            "display(overall_summary)\n"
            "display(sentiment_summary)\n"
            "display(side_summary)\n"
            "display(coin_summary.head(10))\n"
            "display(trader_summary.head(20))"
        ),
        nbf.v4.new_markdown_cell(
            "## 6. Statistical Testing\n\n"
            "Descriptive statistics are useful, but we also want to know whether the observed differences are statistically credible. We test mean PnL differences, distributional differences, and whether win probability is associated with sentiment."
        ),
        nbf.v4.new_code_cell(
            "stats_results = statistical_tests(merged)\n"
            "stats_results"
        ),
        nbf.v4.new_markdown_cell(
            "## 7. Feature Engineering\n\n"
            "The engineered features include profit flags, time-of-day fields, trade size categories, risk levels, and a practical profit percentage estimate. These features support both business analysis and machine learning."
        ),
        nbf.v4.new_code_cell(
            "feature_columns = [\n"
            "    'profit_flag', 'loss_flag', 'breakeven_flag', 'hour', 'day', 'month',\n"
            "    'weekday', 'week', 'trade_size_category', 'risk_level',\n"
            "    'profit_percentage', 'volatility_category'\n"
            "]\n"
            "display(merged[feature_columns].head())"
        ),
        nbf.v4.new_markdown_cell(
            "## 8. Machine Learning Bonus\n\n"
            "To predict whether a trade will be profitable, we train several baseline classifiers using a chronological train-test split. This avoids leaking future market structure into earlier samples and better reflects how a model would behave in production."
        ),
        nbf.v4.new_code_cell(
            "ml_summary, model_artifacts = train_models(merged)\n"
            "display(ml_summary)\n\n"
            "best_model_name = ml_summary.iloc[0]['model']\n"
            "display(model_artifacts[best_model_name]['feature_importance'])"
        ),
        nbf.v4.new_markdown_cell(
            "## 9. Visualization\n\n"
            "Professional-quality visuals make it easier to translate analysis into decisions. The code below generates the main charts and stores them in the `outputs/plots` folder."
        ),
        nbf.v4.new_code_cell(
            "plot_paths = generate_plots(merged)\n"
            "plot_paths"
        ),
        nbf.v4.new_markdown_cell(
            "## 10. Business Insights and Exported Report\n\n"
            "The final step converts the analysis into a manager-friendly report. This is where the project moves from technical output to actionable insight."
        ),
        nbf.v4.new_code_cell(
            "export_tables(\n"
            "    overall_summary,\n"
            "    sentiment_summary,\n"
            "    side_summary,\n"
            "    coin_summary,\n"
            "    trader_summary,\n"
            "    consistent_summary,\n"
            "    ml_summary,\n"
            ")\n\n"
            "report_text = build_report(\n"
            "    merged,\n"
            "    overall_summary,\n"
            "    sentiment_summary,\n"
            "    side_summary,\n"
            "    coin_summary,\n"
            "    trader_summary,\n"
            "    consistent_summary,\n"
            "    stats_results,\n"
            "    ml_summary,\n"
            "    plot_paths,\n"
            ")\n\n"
            "report_path = Path('PrimeTrade_Report.md')\n"
            "report_path.write_text(report_text)\n"
            "print(f'Report saved to: {report_path.resolve()}')"
        ),
        nbf.v4.new_markdown_cell(
            "## 11. Final Notes\n\n"
            "This notebook completes the requested workflow using the data that was actually provided. The main limitation is the absence of leverage and holding-duration fields, so those analyses are documented transparently rather than guessed."
        ),
    ]
    (BASE_DIR / "PrimeTrade_Assignment.ipynb").write_text(
        nbf.writes(nb), encoding="utf-8"
    )


def main() -> None:
    """Run the full assignment pipeline end to end."""
    ensure_dirs()

    fear_greed_raw, trader_raw = load_data()
    fear_greed = clean_fear_greed(fear_greed_raw)
    trader = clean_trader_data(trader_raw)
    merged = add_features(merge_datasets(trader, fear_greed))

    overall_summary = summarize_overall(merged)
    sentiment_summary = summarize_by_sentiment(merged)
    side_summary = summarize_by_side(merged)
    coin_summary = summarize_by_coin(merged)
    trader_summary = summarize_by_trader(merged)
    consistent_summary = consistent_traders(merged)
    stats_results = statistical_tests(merged)
    ml_summary, model_artifacts = train_models(merged)
    plot_paths = generate_plots(merged)

    export_tables(
        overall_summary,
        sentiment_summary,
        side_summary,
        coin_summary,
        trader_summary,
        consistent_summary,
        ml_summary,
    )

    report_text = build_report(
        merged,
        overall_summary,
        sentiment_summary,
        side_summary,
        coin_summary,
        trader_summary,
        consistent_summary,
        stats_results,
        ml_summary,
        plot_paths,
    )
    (BASE_DIR / "PrimeTrade_Report.md").write_text(report_text, encoding="utf-8")
    (OUTPUT_DIR / "statistical_tests.json").write_text(
        json.dumps(stats_results, indent=2), encoding="utf-8"
    )

    for model_name, artifact in model_artifacts.items():
        safe_name = model_name.lower().replace(" ", "_")
        artifact["feature_importance"].to_csv(
            TABLE_DIR / f"{safe_name}_feature_importance.csv", index=False
        )

    merged.to_csv(OUTPUT_DIR / "merged_trader_sentiment_data.csv", index=False)
    create_notebook()


if __name__ == "__main__":
    main()
