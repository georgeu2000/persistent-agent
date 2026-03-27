import os

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import GroupKFold

from .base import CompetitionBase, register_competition

# Seasons with detailed box score stats
_DETAILED_START = 2003
# Only train on recent seasons with detailed stats
_TRAIN_START = 2003


def _parse_seed_number(seed_str):
    """Extract numeric seed from strings like 'W01', 'X16a'."""
    return int("".join(c for c in seed_str[1:] if c.isdigit()))


def _build_team_stats(data_dir, season, prefix):
    """Build per-team aggregate features for a given season and gender prefix (M/W)."""
    detailed_path = os.path.join(data_dir, f"{prefix}RegularSeasonDetailedResults.csv")
    compact_path = os.path.join(data_dir, f"{prefix}RegularSeasonCompactResults.csv")
    seeds_path = os.path.join(data_dir, f"{prefix}NCAATourneySeeds.csv")

    use_detailed = os.path.exists(detailed_path) and season >= _DETAILED_START
    if use_detailed:
        df = pd.read_csv(detailed_path)
    else:
        df = pd.read_csv(compact_path)
    df = df[df["Season"] == season]

    if len(df) == 0:
        return pd.DataFrame()

    # Build stats from winner perspective and loser perspective, then combine
    stats = {}
    for _, row in df.iterrows():
        w, l = row["WTeamID"], row["LTeamID"]
        for team, opp, won in [(w, l, True), (l, w, False)]:
            if team not in stats:
                stats[team] = {"games": 0, "wins": 0, "pts_for": 0, "pts_against": 0}
                if use_detailed:
                    for col in ["FGM", "FGA", "FGM3", "FGA3", "FTM", "FTA",
                                "OR", "DR", "Ast", "TO", "Stl", "Blk"]:
                        stats[team][col] = 0
                        stats[team][f"opp_{col}"] = 0

            s = stats[team]
            s["games"] += 1
            s["wins"] += int(won)
            if won:
                s["pts_for"] += row["WScore"]
                s["pts_against"] += row["LScore"]
                if use_detailed:
                    for col in ["FGM", "FGA", "FGM3", "FGA3", "FTM", "FTA",
                                "OR", "DR", "Ast", "TO", "Stl", "Blk"]:
                        s[col] += row[f"W{col}"]
                        s[f"opp_{col}"] += row[f"L{col}"]
            else:
                s["pts_for"] += row["LScore"]
                s["pts_against"] += row["WScore"]
                if use_detailed:
                    for col in ["FGM", "FGA", "FGM3", "FGA3", "FTM", "FTA",
                                "OR", "DR", "Ast", "TO", "Stl", "Blk"]:
                        s[col] += row[f"L{col}"]
                        s[f"opp_{col}"] += row[f"W{col}"]

    rows = []
    for team_id, s in stats.items():
        g = s["games"]
        r = {
            "TeamID": team_id,
            "Season": season,
            "win_pct": s["wins"] / g,
            "avg_pts": s["pts_for"] / g,
            "avg_pts_against": s["pts_against"] / g,
            "avg_margin": (s["pts_for"] - s["pts_against"]) / g,
        }
        if use_detailed:
            r["fg_pct"] = s["FGM"] / max(s["FGA"], 1)
            r["fg3_pct"] = s["FGM3"] / max(s["FGA3"], 1)
            r["ft_pct"] = s["FTM"] / max(s["FTA"], 1)
            r["avg_or"] = s["OR"] / g
            r["avg_dr"] = s["DR"] / g
            r["avg_ast"] = s["Ast"] / g
            r["avg_to"] = s["TO"] / g
            r["avg_stl"] = s["Stl"] / g
            r["avg_blk"] = s["Blk"] / g
            r["opp_fg_pct"] = s["opp_FGM"] / max(s["opp_FGA"], 1)
        rows.append(r)

    team_df = pd.DataFrame(rows)

    # Add seed info
    seeds = pd.read_csv(seeds_path)
    seeds = seeds[seeds["Season"] == season].copy()
    if len(seeds) > 0:
        seeds["seed_num"] = seeds["Seed"].apply(_parse_seed_number)
        seeds = seeds[["TeamID", "seed_num"]]
        team_df = team_df.merge(seeds, on="TeamID", how="left")
    if "seed_num" not in team_df.columns:
        team_df["seed_num"] = 16  # unseeded teams get worst seed

    team_df["seed_num"] = team_df["seed_num"].fillna(16)
    return team_df


def _make_matchup_features(team_stats, team1_id, team2_id):
    """Create features for a matchup (lower TeamID vs higher TeamID)."""
    t1 = team_stats[team_stats["TeamID"] == team1_id]
    t2 = team_stats[team_stats["TeamID"] == team2_id]

    if len(t1) == 0 or len(t2) == 0:
        return None

    t1 = t1.iloc[0]
    t2 = t2.iloc[0]

    feature_cols = [c for c in team_stats.columns if c not in ("TeamID", "Season")]
    feats = {}
    for col in feature_cols:
        feats[f"diff_{col}"] = t1[col] - t2[col]
        feats[f"t1_{col}"] = t1[col]
        feats[f"t2_{col}"] = t2[col]

    return feats


class MarchManiaCompetition(CompetitionBase):
    slug = "march-machine-learning-mania-2026"
    metric_name = "brier_score"
    higher_is_better = False

    def feature_space(self):
        return {
            "log_transform": [],
            "interactions": [
                ["diff_seed_num", "diff_win_pct"],
                ["diff_avg_margin", "diff_seed_num"],
                ["diff_fg_pct", "diff_avg_dr"],
            ],
            "polynomial": ["diff_seed_num", "diff_win_pct", "diff_avg_margin"],
            "drop_columns": [
                "t1_opp_fg_pct", "t2_opp_fg_pct",
                "t1_avg_or", "t2_avg_or",
            ],
        }

    def load_data(self):
        data_dir = self.data_dir

        # Build training data from historical tournament games
        train_rows = []
        train_seasons = []

        for prefix in ("M", "W"):
            tourney = pd.read_csv(os.path.join(data_dir, f"{prefix}NCAATourneyCompactResults.csv"))
            seasons = sorted(tourney["Season"].unique())
            seasons = [s for s in seasons if s >= _TRAIN_START]

            for season in seasons:
                team_stats = _build_team_stats(data_dir, season, prefix)
                if len(team_stats) == 0:
                    continue

                season_tourney = tourney[tourney["Season"] == season]
                for _, game in season_tourney.iterrows():
                    w, l = game["WTeamID"], game["LTeamID"]
                    t1, t2 = min(w, l), max(w, l)
                    feats = _make_matchup_features(team_stats, t1, t2)
                    if feats is None:
                        continue
                    feats["result"] = 1 if w == t1 else 0
                    train_rows.append(feats)
                    train_seasons.append(season)

        train_df = pd.DataFrame(train_rows)
        y_train = train_df.pop("result")
        X_train = train_df
        X_train["_season"] = train_seasons  # kept for GroupKFold, removed before model

        # Build test data from sample submission
        sub = pd.read_csv(os.path.join(data_dir, "SampleSubmissionStage2.csv"))
        test_rows = []
        test_ids = []

        # Determine prefix by TeamID range (men's IDs are 1xxx, women's are 3xxx)
        team_stats_cache = {}
        for _, row in sub.iterrows():
            parts = row["ID"].split("_")
            season = int(parts[0])
            t1, t2 = int(parts[1]), int(parts[2])
            prefix = "W" if t1 >= 3000 else "M"

            cache_key = (season, prefix)
            if cache_key not in team_stats_cache:
                team_stats_cache[cache_key] = _build_team_stats(data_dir, season, prefix)

            feats = _make_matchup_features(team_stats_cache[cache_key], t1, t2)
            if feats is None:
                feats = {col: 0.0 for col in X_train.columns if col != "_season"}
            test_rows.append(feats)
            test_ids.append(row["ID"])

        X_test = pd.DataFrame(test_rows)
        # Ensure same columns
        for col in X_train.columns:
            if col != "_season" and col not in X_test.columns:
                X_test[col] = 0.0
        X_test = X_test[[c for c in X_train.columns if c != "_season"]]

        return X_train, y_train, X_test, pd.Series(test_ids)

    def prepare_features(self, X_train, config=None, *, X_test=None,
                         y_train=None):
        X_train, X_test = super().prepare_features(
            X_train, config, X_test=X_test, y_train=y_train)
        X_train = X_train.drop(columns=["_season"], errors="ignore")
        X_test = X_test.drop(columns=["_season"], errors="ignore")
        return X_train, X_test

    def get_cv_groups(self, X):
        return X["_season"] if "_season" in X.columns else None

    def predict(self, model, X):
        if hasattr(model, "predict_proba"):
            return model.predict_proba(X)[:, 1]
        elif hasattr(model, "decision_function"):
            from scipy.special import expit
            return expit(model.decision_function(X))
        raise ValueError(f"{type(model).__name__} has no predict_proba or decision_function")

    def score(self, y_true, y_pred):
        return float(brier_score_loss(y_true, y_pred))

    def format_submission(self, test_ids, predictions):
        return pd.DataFrame({"ID": test_ids, "Pred": predictions})

    def get_cv_splitter(self, config):
        n_folds = config.get("n_folds", 3)
        return GroupKFold(n_splits=n_folds)


register_competition(MarchManiaCompetition)
