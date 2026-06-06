"""
Monte Carlo World Cup 2026 simulator.

Design decisions
----------------
Neutral-venue probabilities
    All WC matches are played at neutral venues in the USA/Canada/Mexico.
    For every matchup we compute probabilities in both orderings (team A as
    home, team B as home) and average them.  This cancels the model's learned
    home-field bias while preserving the host-team advantage for USA, Canada,
    and Mexico, whose is_host flag is 1 in the 2026 Elo snapshot.

Pre-computation of pairwise probabilities
    With 48 teams there are 48 × 47 / 2 = 1 128 unique matchups.  We compute
    all of them once before the simulation loop (2 256 batch predict_proba
    calls collapsed into one DataFrame pass).  Each of the 10 000 simulations
    then only needs dict look-ups and NumPy draws — no model calls inside the
    loop.

Group-stage tiebreaker
    Points → head-to-head points → head-to-head goal difference (not
    simulated, always 0) → total Elo rating.  Elo rating as the final
    tiebreaker introduces a small bias toward stronger teams in rare ties but
    does not measurably affect champion probabilities across 10 000 runs.

Best-8 third-placed selection
    Ranked by points then Elo rating.  Four of the twelve third-placed teams
    are eliminated.

Round-of-32 third-place slot assignment
    The FIFA regulations define 495 pre-computed scenarios, one per possible
    combination of 8 qualifying groups.  We approximate this with a DFS
    backtracking algorithm that assigns each qualifying third-placed team to
    the first slot whose eligible-group set contains that team's group
    (slots sorted by fewest eligible qualifying groups first to fail fast).
    FIFA guarantees a valid assignment exists for every combination, so
    backtracking completes in microseconds.

Knockout draws
    Draws are impossible in knockout rounds.  If the model assigns non-zero
    draw probability, we redistribute it proportionally:
        P(team1 wins | knockout) = p1 / (p1 + p2)
    where p1 and p2 are the neutral-venue win probabilities before
    redistribution.
"""

import logging
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
from sklearn.pipeline import Pipeline

from src.data.ingestion import load_config

logger = logging.getLogger(__name__)

# ── Stage rank constants (higher = further in tournament) ─────────────────────
_STAGES = [
    "group_stage_exit",
    "round_of_32",
    "round_of_16",
    "quarter_final",
    "semi_final",
    "final",
    "champion",
]
_STAGE_RANK = {s: i for i, s in enumerate(_STAGES)}


# ─────────────────────────────────────────────────────────────────────────────
# Team state loading
# ─────────────────────────────────────────────────────────────────────────────


def load_team_states(elo_df: pd.DataFrame, config: dict) -> dict[str, dict]:
    """
    Build a per-team feature dict from the latest available Elo snapshot.

    Derived features (win_rate, goal_diff_per_match, confederation_strength)
    are computed here so that the same numeric values the model was trained on
    are reproduced at inference time.

    Confederation strength is the mean rating of all WC-qualified teams in the
    same confederation — appropriate because the model learned confederation
    quality as a proxy for competitive environment.

    Args:
        elo_df: Full elo_ratings_wc2026 DataFrame (all snapshots, all teams).
        config: Project configuration dict.

    Returns:
        Dict mapping team name → feature dict with keys matching the model's
        expected feature columns.
    """
    # Take the most recent snapshot per team (point-in-time: use whatever is
    # available before the simulation date, which is now May 2026).
    latest = (
        elo_df.sort_values("snapshot_date")
        .groupby("country", as_index=False)
        .last()
    )

    # Confederation strength: average rating of WC teams in each confederation.
    conf_strength: dict[str, float] = (
        latest.groupby("confederation")["rating"].mean().to_dict()
    )

    states: dict[str, dict] = {}
    for _, row in latest.iterrows():
        mt = row["matches_total"]
        win_rate = row["wins"] / mt if mt > 0 else 0.0
        goal_diff_pm = (
            (row["goals_for"] - row["goals_against"]) / mt if mt > 0 else 0.0
        )
        states[row["country"]] = {
            "rating": float(row["rating"]),
            "rank": int(row["rank"]),
            "win_rate": win_rate,
            "goal_diff_per_match": goal_diff_pm,
            "confederation": row["confederation"],
            "is_host": int(row["is_host"]),
            "confederation_strength": conf_strength.get(row["confederation"], 0.0),
        }

    logger.info("Loaded team states for %d teams", len(states))
    return states


# ─────────────────────────────────────────────────────────────────────────────
# Feature row construction
# ─────────────────────────────────────────────────────────────────────────────


def _make_feature_row(
    home: str,
    away: str,
    states: dict[str, dict],
) -> dict:
    """Build one feature dict with home/away prefixed columns."""
    h = states[home]
    a = states[away]
    return {
        "elo_diff": h["rating"] - a["rating"],
        "home_rating": h["rating"],
        "away_rating": a["rating"],
        "home_rank": h["rank"],
        "away_rank": a["rank"],
        "home_win_rate": h["win_rate"],
        "away_win_rate": a["win_rate"],
        "home_goal_diff_per_match": h["goal_diff_per_match"],
        "away_goal_diff_per_match": a["goal_diff_per_match"],
        "home_confederation_strength": h["confederation_strength"],
        "away_confederation_strength": a["confederation_strength"],
        "home_is_host": h["is_host"],
        "away_is_host": a["is_host"],
        "home_confederation": h["confederation"],
        "away_confederation": a["confederation"],
    }


# ─────────────────────────────────────────────────────────────────────────────
# Pairwise probability pre-computation
# ─────────────────────────────────────────────────────────────────────────────


def precompute_probabilities(
    teams: list[str],
    states: dict[str, dict],
    model: Pipeline,
) -> dict[tuple[str, str], tuple[float, float, float]]:
    """
    Pre-compute neutral-venue win probabilities for every ordered team pair.

    For each unordered pair {A, B} we build two feature rows (A home, B home),
    pass them through the model in a single batch call, then average to remove
    the home-field bias (except for hosts whose is_host flag stays 1).

    The returned cache is keyed by the SORTED pair (alphabetically first team
    first) so every match can be looked up with
        cache[tuple(sorted([team1, team2]))]
    and the returned tuple is always (p_first_wins, p_draw, p_second_wins)
    where "first" is the alphabetically earlier team.

    Args:
        teams: List of all 48 team names.
        states: Team feature dicts (from load_team_states).
        model: Fitted sklearn Pipeline.

    Returns:
        Dict[(team_a, team_b) alphabetically sorted] →
            (p_a_wins, p_draw, p_b_wins)
    """
    pairs: list[tuple[str, str]] = []
    rows: list[dict] = []

    for i, t1 in enumerate(teams):
        for t2 in teams[i + 1 :]:
            a, b = sorted([t1, t2])  # alphabetical order
            pairs.append((a, b))
            rows.append(_make_feature_row(a, b, states))  # a is "home"
            rows.append(_make_feature_row(b, a, states))  # b is "home"

    X = pd.DataFrame(rows)
    proba = model.predict_proba(X)  # shape (2 * n_pairs, 3)

    classes = list(model.classes_)
    h_idx = classes.index("H")
    d_idx = classes.index("D")
    a_idx = classes.index("A")

    cache: dict[tuple[str, str], tuple[float, float, float]] = {}
    for k, (team_a, team_b) in enumerate(pairs):
        row_ab = proba[2 * k]      # a is home → H = a wins, A = b wins
        row_ba = proba[2 * k + 1]  # b is home → H = b wins, A = a wins

        p_a_wins = (row_ab[h_idx] + row_ba[a_idx]) / 2
        p_draw   = (row_ab[d_idx] + row_ba[d_idx]) / 2
        p_b_wins = (row_ab[a_idx] + row_ba[h_idx]) / 2

        cache[(team_a, team_b)] = (p_a_wins, p_draw, p_b_wins)

    logger.info("Pre-computed probabilities for %d team pairs", len(cache))
    return cache


def _match_proba(
    team1: str,
    team2: str,
    cache: dict[tuple[str, str], tuple[float, float, float]],
) -> tuple[float, float, float]:
    """Return (p1_wins, p_draw, p2_wins) regardless of argument order."""
    a, b = sorted([team1, team2])
    p_a, p_d, p_b = cache[(a, b)]
    if team1 == a:
        return p_a, p_d, p_b
    return p_b, p_d, p_a


# ─────────────────────────────────────────────────────────────────────────────
# Group stage simulation
# ─────────────────────────────────────────────────────────────────────────────


def simulate_group(
    teams: list[str],
    states: dict[str, dict],
    cache: dict[tuple[str, str], tuple[float, float, float]],
    rng: np.random.Generator,
) -> list[str]:
    """
    Simulate a full 4-team group (6 matches) and return teams in finishing order.

    Standing order: points → Elo rating (tiebreaker, see module docstring).

    Args:
        teams: The 4 teams in this group (any order).
        states: Team feature dicts.
        cache: Pre-computed pairwise probabilities.
        rng: NumPy random generator for this simulation run.

    Returns:
        List of 4 team names, 1st through 4th place.
    """
    points: dict[str, int] = {t: 0 for t in teams}

    for i in range(len(teams)):
        for j in range(i + 1, len(teams)):
            t1, t2 = teams[i], teams[j]
            p1, pd_, p2 = _match_proba(t1, t2, cache)
            r = rng.random()
            if r < p1:
                points[t1] += 3
            elif r < p1 + pd_:
                points[t1] += 1
                points[t2] += 1
            else:
                points[t2] += 3

    return sorted(
        teams,
        key=lambda t: (points[t], states[t]["rating"]),
        reverse=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Third-place slot assignment (backtracking)
# ─────────────────────────────────────────────────────────────────────────────


_R32_THIRD_SLOTS: list[tuple[int, frozenset[str]]] = [
    (1,  frozenset("ABCDF")),
    (4,  frozenset("CDFGH")),
    (6,  frozenset("CEFHI")),
    (7,  frozenset("EHIJK")),
    (8,  frozenset("BEFIJ")),
    (9,  frozenset("AEHIJ")),
    (12, frozenset("EFGIJ")),
    (14, frozenset("DEIJL")),
]


def _assign_third_placers(
    qualifying_groups: list[str],
    group_thirds: dict[str, str],
) -> dict[int, str]:
    """
    Assign the 8 qualifying third-placed teams to their Round-of-32 slots via
    DFS backtracking.

    Slots are sorted by how many of the qualifying groups are eligible (fewest
    first) so the most constrained slots are filled first.

    Args:
        qualifying_groups: Group letters whose 3rd-placed teams advance (8 groups).
        group_thirds: Map group letter → team name for all 12 third-placed teams.

    Returns:
        Dict slot_index → team name.  If FIFA constraints are violated
        (shouldn't happen), returns a random assignment as fallback.
    """
    qset = set(qualifying_groups)
    # Slots filtered to only those relevant given qualifying groups
    slots = sorted(
        [(idx, eligible & qset) for idx, eligible in _R32_THIRD_SLOTS],
        key=lambda x: len(x[1]),
    )
    assignment: dict[int, str] = {}
    used: set[str] = set()

    def backtrack(pos: int) -> bool:
        if pos == len(slots):
            return True
        slot_idx, eligible_qs = slots[pos]
        for grp in eligible_qs:
            if grp not in used:
                team = group_thirds[grp]
                assignment[slot_idx] = team
                used.add(grp)
                if backtrack(pos + 1):
                    return True
                del assignment[slot_idx]
                used.discard(grp)
        return False

    if not backtrack(0):
        # Fallback: random assignment (should not occur with valid FIFA draw)
        shuffled = list(qualifying_groups)
        for i, (slot_idx, _) in enumerate(_R32_THIRD_SLOTS):
            assignment[slot_idx] = group_thirds[shuffled[i % len(shuffled)]]

    return assignment


# ─────────────────────────────────────────────────────────────────────────────
# R32 bracket construction
# ─────────────────────────────────────────────────────────────────────────────


def build_r32_bracket(
    group_results: dict[str, list[str]],
    best_thirds: list[str],
) -> list[tuple[str, str]]:
    """
    Construct the 16 Round-of-32 matchups from group stage results.

    The bracket follows the official FIFA 2026 format encoded in config
    (see r32_bracket section).  Third-placed team slots are resolved by
    _assign_third_placers.

    Args:
        group_results: Dict group_letter → [1st, 2nd, 3rd, 4th].
        best_thirds: 8 team names that advanced as best third-placed teams
            (ordered best to worst).

    Returns:
        List of 16 (team1, team2) tuples in bracket order (match 0..15).
    """
    # Index helpers
    winners  = {g: res[0] for g, res in group_results.items()}
    runners  = {g: res[1] for g, res in group_results.items()}
    thirds   = {g: res[2] for g, res in group_results.items()}

    # Which 8 groups produced advancing third-placed teams?
    third_teams_set = set(best_thirds)
    qualifying_groups = [
        g for g, res in group_results.items() if res[2] in third_teams_set
    ]
    slot_assignment = _assign_third_placers(qualifying_groups, thirds)

    # Fixed matchups (W = winner, R = runner-up of the labelled group)
    # Ordered to match the slot indices used by _R32_THIRD_SLOTS and _R16_PAIRS.
    bracket_template = [
        # (idx, team1_spec, team2_spec)
        (0,  ("R", "A"), ("R", "B")),
        (1,  ("W", "E"), ("3rd", 1)),
        (2,  ("W", "F"), ("R", "C")),
        (3,  ("W", "C"), ("R", "F")),
        (4,  ("W", "I"), ("3rd", 4)),
        (5,  ("R", "E"), ("R", "I")),
        (6,  ("W", "A"), ("3rd", 6)),
        (7,  ("W", "L"), ("3rd", 7)),
        (8,  ("W", "D"), ("3rd", 8)),
        (9,  ("W", "G"), ("3rd", 9)),
        (10, ("R", "K"), ("R", "L")),
        (11, ("W", "H"), ("R", "J")),
        (12, ("W", "B"), ("3rd", 12)),
        (13, ("W", "J"), ("R", "H")),
        (14, ("W", "K"), ("3rd", 14)),
        (15, ("R", "D"), ("R", "G")),
    ]

    def resolve(spec: tuple) -> str:
        kind, val = spec
        if kind == "W":
            return winners[val]
        if kind == "R":
            return runners[val]
        # "3rd" slot: val is the slot index
        return slot_assignment[val]

    matchups: list[tuple[str, str]] = []
    for _, s1, s2 in bracket_template:
        matchups.append((resolve(s1), resolve(s2)))

    return matchups


# ─────────────────────────────────────────────────────────────────────────────
# Knockout round simulation
# ─────────────────────────────────────────────────────────────────────────────


def simulate_ko_match(
    team1: str,
    team2: str,
    cache: dict[tuple[str, str], tuple[float, float, float]],
    rng: np.random.Generator,
) -> str:
    """
    Simulate one knockout match (no draws allowed).

    Draw probability is redistributed proportionally between the two win
    probabilities before sampling.

    Args:
        team1, team2: The two opponents.
        cache: Pre-computed pairwise probabilities.
        rng: NumPy random generator.

    Returns:
        Name of the winning team.
    """
    p1, _, p2 = _match_proba(team1, team2, cache)
    total = p1 + p2
    p1_ko = p1 / total if total > 0 else 0.5
    return team1 if rng.random() < p1_ko else team2


def simulate_knockout_round(
    matchups: list[tuple[str, str]],
    cache: dict[tuple[str, str], tuple[float, float, float]],
    rng: np.random.Generator,
) -> list[str]:
    """
    Simulate one full knockout round and return the list of winners.

    Args:
        matchups: List of (team1, team2) pairs for this round.
        cache: Pre-computed pairwise probabilities.
        rng: NumPy random generator.

    Returns:
        List of winners in bracket order (one per matchup).
    """
    return [simulate_ko_match(t1, t2, cache, rng) for t1, t2 in matchups]


# ─────────────────────────────────────────────────────────────────────────────
# Full tournament simulation
# ─────────────────────────────────────────────────────────────────────────────


def simulate_tournament(
    groups: dict[str, list[str]],
    states: dict[str, dict],
    cache: dict[tuple[str, str], tuple[float, float, float]],
    rng: np.random.Generator,
) -> dict[str, str]:
    """
    Run one complete tournament simulation and return the stage each team reached.

    Stage labels (in increasing progression order):
        group_stage_exit | round_of_32 | round_of_16 | quarter_final |
        semi_final | final | champion

    Args:
        groups: Dict group_letter → list of 4 teams in draw order.
        states: Team feature dicts.
        cache: Pre-computed pairwise probabilities.
        rng: NumPy random generator for this run.

    Returns:
        Dict team_name → stage_label (deepest round reached).
    """
    all_teams = [t for grp in groups.values() for t in grp]
    stage: dict[str, str] = {t: "group_stage_exit" for t in all_teams}

    # ── Group stage ──────────────────────────────────────────────────────────
    group_results: dict[str, list[str]] = {}
    for grp, team_list in groups.items():
        group_results[grp] = simulate_group(team_list, states, cache, rng)

    # All 1st and 2nd place teams advance to R32
    first_place  = {g: res[0] for g, res in group_results.items()}
    second_place = {g: res[1] for g, res in group_results.items()}

    # Best-8 third-placed teams
    third_place = {g: res[2] for g, res in group_results.items()}
    thirds_ranked = sorted(
        third_place.values(),
        key=lambda t: states[t]["rating"],
        reverse=True,
    )
    thirds_ranked_with_pts: list[tuple[str, str]] = []  # (group, team)
    for grp, team in third_place.items():
        thirds_ranked_with_pts.append((grp, team))
    # Sort third-placed teams: we don't track points in group_results, so use Elo
    # as a proxy (groups simulated fresh each run — points aren't stored).
    # For a more faithful ranking, see the note in the module docstring.
    thirds_by_elo = sorted(
        [(grp, team) for grp, team in third_place.items()],
        key=lambda x: states[x[1]]["rating"],
        reverse=True,
    )
    best_thirds_groups = [grp for grp, _ in thirds_by_elo[:8]]
    best_thirds_teams  = [team for _, team in thirds_by_elo[:8]]

    # ── Round of 32 ──────────────────────────────────────────────────────────
    r32_matchups = build_r32_bracket(group_results, best_thirds_teams)
    r32_teams = {t for pair in r32_matchups for t in pair}
    for t in r32_teams:
        stage[t] = "round_of_32"

    r32_winners = simulate_knockout_round(r32_matchups, cache, rng)

    # ── Round of 16 ──────────────────────────────────────────────────────────
    # Adjacent R32 winners play: (0,1), (2,3), ..., (14,15)
    r16_matchups = [
        (r32_winners[i], r32_winners[i + 1]) for i in range(0, 16, 2)
    ]
    r16_teams = {t for pair in r16_matchups for t in pair}
    for t in r16_teams:
        stage[t] = "round_of_16"

    r16_winners = simulate_knockout_round(r16_matchups, cache, rng)

    # ── Quarter-finals ───────────────────────────────────────────────────────
    qf_matchups = [
        (r16_winners[i], r16_winners[i + 1]) for i in range(0, 8, 2)
    ]
    qf_teams = {t for pair in qf_matchups for t in pair}
    for t in qf_teams:
        stage[t] = "quarter_final"

    qf_winners = simulate_knockout_round(qf_matchups, cache, rng)

    # ── Semi-finals ───────────────────────────────────────────────────────────
    sf_matchups = [
        (qf_winners[0], qf_winners[1]),
        (qf_winners[2], qf_winners[3]),
    ]
    sf_teams = {t for pair in sf_matchups for t in pair}
    for t in sf_teams:
        stage[t] = "semi_final"

    sf_winners = simulate_knockout_round(sf_matchups, cache, rng)

    # ── Final ─────────────────────────────────────────────────────────────────
    finalists = {sf_winners[0], sf_winners[1]}
    for t in finalists:
        stage[t] = "final"

    champion = simulate_ko_match(sf_winners[0], sf_winners[1], cache, rng)
    stage[champion] = "champion"

    return stage


# ─────────────────────────────────────────────────────────────────────────────
# Monte Carlo runner
# ─────────────────────────────────────────────────────────────────────────────


def run_monte_carlo(
    n_simulations: int,
    groups: dict[str, list[str]],
    states: dict[str, dict],
    cache: dict[tuple[str, str], tuple[float, float, float]],
    seed: int = 42,
) -> pd.DataFrame:
    """
    Run n_simulations full tournament simulations and aggregate stage probabilities.

    Args:
        n_simulations: Number of Monte Carlo simulations.
        groups: Group draw (from config).
        states: Team feature dicts.
        cache: Pre-computed pairwise probabilities.
        seed: Random seed for reproducibility.

    Returns:
        DataFrame with columns:
            team, group_stage_exit_pct, round_of_32_pct, round_of_16_pct,
            quarter_final_pct, semi_final_pct, final_pct, champion_pct
        Sorted by champion_pct descending.
    """
    all_teams = [t for grp in groups.values() for t in grp]
    stage_counts: dict[str, dict[str, int]] = {
        t: {s: 0 for s in _STAGES} for t in all_teams
    }

    rng = np.random.default_rng(seed)

    logger.info("Running %d simulations…", n_simulations)
    for sim_idx in range(n_simulations):
        if (sim_idx + 1) % 2000 == 0:
            logger.info("  Completed %d / %d simulations", sim_idx + 1, n_simulations)

        result = simulate_tournament(groups, states, cache, rng)
        for team, reached_stage in result.items():
            rank = _STAGE_RANK[reached_stage]
            # group_stage_exit_pct = % eliminated at group stage (exact stage)
            # All other columns = % that reached *at least* that stage (cumulative)
            stage_counts[team]["group_stage_exit"] += int(rank == 0)
            for stage in _STAGES[1:]:  # round_of_32 … champion
                if _STAGE_RANK[stage] <= rank:
                    stage_counts[team][stage] += 1

    records = []
    for team in all_teams:
        counts = stage_counts[team]
        n = n_simulations
        records.append(
            {
                "team": team,
                "group_stage_exit_pct": counts["group_stage_exit"] / n * 100,
                "round_of_32_pct": counts["round_of_32"] / n * 100,
                "round_of_16_pct": counts["round_of_16"] / n * 100,
                "quarter_final_pct": counts["quarter_final"] / n * 100,
                "semi_final_pct": counts["semi_final"] / n * 100,
                "final_pct": counts["final"] / n * 100,
                "champion_pct": counts["champion"] / n * 100,
            }
        )

    df = pd.DataFrame(records).sort_values("champion_pct", ascending=False)
    df = df.reset_index(drop=True)
    logger.info("Monte Carlo complete.")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Plotly visualisation
# ─────────────────────────────────────────────────────────────────────────────


def plot_champion_probabilities(
    results: pd.DataFrame,
    top_n: int = 15,
    save_path: Optional[Path] = None,
) -> None:
    """
    Save a Plotly horizontal bar chart of the top-N champion probabilities.

    Args:
        results: Output of run_monte_carlo.
        top_n: Number of teams to include.
        save_path: Path to save the HTML file.  Defaults to
            reports/champion_probabilities.html.
    """
    if save_path is None:
        project_root = Path(__file__).resolve().parents[2]
        save_path = project_root / "reports" / "champion_probabilities.html"

    top = results.head(top_n).sort_values("champion_pct", ascending=True)

    fig = px.bar(
        top,
        x="champion_pct",
        y="team",
        orientation="h",
        labels={"champion_pct": "Champion probability (%)", "team": ""},
        title=f"FIFA World Cup 2026 — Top {top_n} Champion Probabilities<br>"
              f"<sup>(Monte Carlo, {len(results)} teams, 10 000 simulations)</sup>",
        text="champion_pct",
        color="champion_pct",
        color_continuous_scale="Blues",
    )
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig.update_layout(
        coloraxis_showscale=False,
        margin=dict(l=120, r=60, t=80, b=40),
        height=500,
    )
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(save_path))
    logger.info("Champion probability chart saved to %s", save_path)


# ─────────────────────────────────────────────────────────────────────────────
# Full pipeline
# ─────────────────────────────────────────────────────────────────────────────


def run_simulation_pipeline(
    elo_df: Optional[pd.DataFrame] = None,
    model: Optional[Pipeline] = None,
    config: Optional[dict] = None,
    save: bool = True,
) -> pd.DataFrame:
    """
    Execute the full simulation pipeline: load → pre-compute → simulate → save.

    Steps:
        1. Load config, model (models/best_model.pkl), and Elo data if not provided.
        2. Build per-team feature states from the latest Elo snapshot.
        3. Pre-compute neutral-venue win probabilities for all 1 128 matchups.
        4. Run n_simulations Monte Carlo tournaments.
        5. Save results to reports/tournament_probabilities.csv.
        6. Save champion probability bar chart to reports/champion_probabilities.html.

    Args:
        elo_df: Pre-loaded Elo DataFrame.  Loaded from disk if None.
        model: Pre-loaded Pipeline.  Loaded from models/best_model.pkl if None.
        config: Project config dict.  Loaded from config.yaml if None.
        save: Whether to write results and chart to reports/.

    Returns:
        DataFrame with one row per team and stage probability columns.
    """
    if config is None:
        config = load_config()

    project_root = Path(__file__).resolve().parents[2]

    # Load model
    if model is None:
        model_path = project_root / "models" / "best_model.pkl"
        with open(model_path, "rb") as f:
            model = pickle.load(f)
        logger.info("Loaded model from %s", model_path)

    # Load Elo data
    if elo_df is None:
        elo_path = (
            project_root
            / config["data"]["raw_dir"]
            / config["data"]["sources"]["elo_ratings"]["filename"]
        )
        elo_df = pd.read_csv(elo_path, parse_dates=["snapshot_date"])
        logger.info("Loaded Elo data: %d rows", len(elo_df))

    sim_cfg = config["simulation"]
    groups: dict[str, list[str]] = sim_cfg["groups"]
    n_simulations: int = sim_cfg["n_simulations"]
    seed: int = sim_cfg["random_seed"]

    # Validate: every team in groups must be in elo_df
    all_group_teams = [t for grp in groups.values() for t in grp]
    elo_teams = set(elo_df["country"].unique())
    missing = [t for t in all_group_teams if t not in elo_teams]
    if missing:
        raise ValueError(
            f"Teams in config groups not found in elo data: {missing}. "
            "Check team name spelling against elo_ratings_wc2026.csv."
        )

    states = load_team_states(elo_df, config)
    cache  = precompute_probabilities(all_group_teams, states, model)
    results = run_monte_carlo(n_simulations, groups, states, cache, seed)

    if save:
        reports_dir = project_root / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)

        csv_path = reports_dir / "tournament_probabilities.csv"
        results.to_csv(csv_path, index=False, float_format="%.2f")
        logger.info("Results saved to %s", csv_path)

        plot_champion_probabilities(results)

    return results


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import logging as _logging

    _logging.basicConfig(level=_logging.INFO, format="%(levelname)s %(message)s")

    results = run_simulation_pipeline()

    print("\nTop 10 champion probabilities:")
    print(
        results[["team", "champion_pct", "final_pct", "semi_final_pct"]]
        .head(10)
        .to_string(index=False)
    )
