import os
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score
from scipy.stats import poisson

# ---------------- CONFIG ----------------
pl_folder = 'premierLeagueData/'
ch_folder = 'Championship/'

# model & blending
PL_BASE_WEIGHT = 2.0
CH_BASE_WEIGHT = 1.0
RECENCY_BOOST_MAX = 1.0
BLEND_ALPHA = 0.55

# promotion-specific
PROMOTED_ATTACK_MULT = 0.82
PROMOTED_VS_PL_BOOST = 1.07

# other tuning
MAX_GOALS = 6
HOME_ADV = 1.08
RECENT_FORM_FACTOR = 0.12
MARGIN_BOOST_FACTOR = 2.0

# ---------------- HELPERS ----------------
def safe_read_csv(path):
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    return df

def parse_date_col(df, col='Date'):
    if col in df.columns:
        df['Date_parsed'] = pd.to_datetime(df[col], dayfirst=True, errors='coerce')
    else:
        df['Date_parsed'] = pd.NaT
    return df

def season_year_from_name(name):
    try:
        return int(name.split('-')[-1])
    except:
        return None

# ---------------- LOAD DATA ----------------
def load_all_seasons(pl_folder, ch_folder):
    rows = []
    for folder, league in [(pl_folder, 'PL'), (ch_folder, 'CH')]:
        if os.path.exists(folder):
            for f in sorted(os.listdir(folder)):
                if not f.endswith('.csv'):
                    continue
                path = os.path.join(folder, f)
                df = safe_read_csv(path)
                df = parse_date_col(df, 'Date')
                df['__season'] = os.path.splitext(f)[0]
                df['__league'] = league
                df['__season_year'] = season_year_from_name(os.path.splitext(f)[0])
                rows.append(df)
    if not rows:
        return pd.DataFrame(), None, None
    all_df = pd.concat(rows, ignore_index=True)
    all_df['__season_year'] = all_df['__season_year'].fillna(all_df['Date_parsed'].dt.year)
    min_year = int(np.nanmin(all_df['__season_year'].dropna())) if not all_df['__season_year'].dropna().empty else None
    max_year = int(np.nanmax(all_df['__season_year'].dropna())) if not all_df['__season_year'].dropna().empty else None
    return all_df, min_year, max_year

all_df, min_year, max_year = load_all_seasons(pl_folder, ch_folder)
if all_df.empty:
    raise SystemExit("No CSV files found. Put CSVs in the folders and try again.")

# ---------------- NORMALISE ----------------
name_map = {
    "Man United": "Man United",
    "Wolves": "Wolves",
    "Nott'm Forest": "Nottingham Forest",
    "West Ham": "West Ham",
    "Man City": "Man City",
    "Newcastle United": "Newcastle",
    "Leeds United": "Leeds",
}
for col in ['HomeTeam', 'AwayTeam']:
    if col in all_df.columns:
        all_df[col] = all_df[col].replace(name_map)

for c in ['FTHG', 'FTAG', 'HS', 'AS', 'HST', 'AST']:
    all_df[c] = pd.to_numeric(all_df.get(c, 0), errors='coerce').fillna(0).astype(int)

# xG proxy
all_df['H_xg_proxy'] = 0.12 * all_df['HST'] + 0.03 * (all_df['HS'] - all_df['HST'])
all_df['A_xg_proxy'] = 0.12 * all_df['AST'] + 0.03 * (all_df['AS'] - all_df['AST'])
all_df = all_df.sort_values('Date_parsed').reset_index(drop=True)

# ---------------- DETECT PROMOTED RECENT ----------------
# Determine which teams played mostly in Championship in the most recent season year
recent_year = max_year
recent_df = all_df[all_df['__season_year'] == recent_year] if recent_year is not None else pd.DataFrame()
promoted_recent = set()
pl_experience = {}  # fraction of matches in PL in last 2 seasons

# compute per-team counts in most recent season
if not recent_df.empty:
    counts = recent_df.groupby(['HomeTeam', '__league']).size().groupby(level=0).sum()
    # simpler detection: if team appears in recent season mostly under CH league then flag
    teams_in_recent = pd.unique(pd.concat([recent_df['HomeTeam'], recent_df['AwayTeam']]))
    for t in teams_in_recent:
        t_rows = recent_df[(recent_df['HomeTeam'] == t) | (recent_df['AwayTeam'] == t)]
        if t_rows.empty:
            continue
        ch_count = int((t_rows['__league'] == 'CH').sum())
        pl_count = int((t_rows['__league'] == 'PL').sum())
        # if they had more CH matches than PL in recent season mark as promoted_recent
        if ch_count > pl_count:
            promoted_recent.add(t)

# compute pl experience ratio over last 2 seasons (if available)
latest_two_years = [y for y in [max_year, max_year - 1] if y is not None]
for t in pd.unique(pd.concat([all_df['HomeTeam'], all_df['AwayTeam']])):
    sel = all_df[all_df['__season_year'].isin(latest_two_years)]
    sel_t = sel[(sel['HomeTeam'] == t) | (sel['AwayTeam'] == t)]
    if sel_t.empty:
        pl_experience[t] = 0.0
    else:
        pl_matches = sel_t[sel_t['__league'] == 'PL'].shape[0]
        total_matches = sel_t.shape[0]
        pl_experience[t] = float(pl_matches) / float(total_matches) if total_matches > 0 else 0.0

# ---------------- TEAM AGGREGATES ----------------
teams = pd.unique(pd.concat([all_df['HomeTeam'], all_df['AwayTeam']]))
team_stats = {t: {'matches':0,'home_matches':0,'away_matches':0,
                  'goals_for':0,'goals_against':0,'home_goals':0,'away_goals':0,
                  'home_conceded':0,'away_conceded':0,'xg_total':0.0,'recent':[]} for t in teams}

for _, r in all_df.iterrows():
    h = r['HomeTeam']; a = r['AwayTeam']
    gh = int(r['FTHG']); ga = int(r['FTAG'])
    hxg = float(r['H_xg_proxy']); axg = float(r['A_xg_proxy'])

    team_stats[h]['matches'] += 1
    team_stats[h]['home_matches'] += 1
    team_stats[h]['goals_for'] += gh
    team_stats[h]['goals_against'] += ga
    team_stats[h]['home_goals'] += gh
    team_stats[h]['home_conceded'] += ga
    team_stats[h]['xg_total'] += hxg
    if gh > ga:
        team_stats[h]['recent'].append(1)
    elif gh == ga:
        team_stats[h]['recent'].append(0.5)
    else:
        team_stats[h]['recent'].append(0)

    team_stats[a]['matches'] += 1
    team_stats[a]['away_matches'] += 1
    team_stats[a]['goals_for'] += ga
    team_stats[a]['goals_against'] += gh
    team_stats[a]['away_goals'] += ga
    team_stats[a]['away_conceded'] += gh
    team_stats[a]['xg_total'] += axg
    if ga > gh:
        team_stats[a]['recent'].append(1)
    elif ga == gh:
        team_stats[a]['recent'].append(0.5)
    else:
        team_stats[a]['recent'].append(0)

# league averages
total_home_goals = all_df['FTHG'].sum()
total_away_goals = all_df['FTAG'].sum()
n_matches = len(all_df)
avg_home_goals = total_home_goals / n_matches if n_matches>0 else 1.0
avg_away_goals = total_away_goals / n_matches if n_matches>0 else 1.0

rows = []
for t, v in team_stats.items():
    matches = max(1, v['matches'])
    home_matches = max(1, v['home_matches'])
    away_matches = max(1, v['away_matches'])
    rows.append({
        'team': t,
        'matches': matches,
        'home_matches': home_matches,
        'away_matches': away_matches,
        'goals_per_game': v['goals_for']/matches,
        'conceded_per_game': v['goals_against']/matches,
        'home_goals_per_game': v['home_goals']/home_matches if home_matches>0 else 0.0,
        'away_goals_per_game': v['away_goals']/away_matches if away_matches>0 else 0.0,
        'home_conceded_per_game': v.get('home_conceded',0)/home_matches if home_matches>0 else 0.0,
        'away_conceded_per_game': v.get('away_conceded',0)/away_matches if away_matches>0 else 0.0,
        'xg_per_game': v['xg_total']/matches if matches>0 else 0.0,
        'recent_form': float(np.mean(v['recent'][-6:])) if v['recent'] else 0.0,
        'promoted_recent': (1 if t in promoted_recent else 0),
        'pl_experience_ratio': float(pl_experience.get(t, 0.0))
    })
team_summary_df = pd.DataFrame(rows).set_index('team')

# ---------------- H2H ----------------
def h2h_stats(df, home_team, away_team):
    sel = df[((df['HomeTeam']==home_team)&(df['AwayTeam']==away_team))|
             ((df['HomeTeam']==away_team)&(df['AwayTeam']==home_team))]
    if sel.empty:
        return {'matches':0,'home_wins':0,'away_wins':0,'draws':0}
    hw=aw=dr=0
    for _, r in sel.iterrows():
        gh,ga = int(r['FTHG']), int(r['FTAG'])
        if r['HomeTeam']==home_team:
            if gh>ga: hw+=1
            elif gh<ga: aw+=1
            else: dr+=1
        else:
            if gh>ga: aw+=1
            elif gh<ga: hw+=1
            else: dr+=1
    return {'matches':len(sel),'home_wins':hw,'away_wins':aw,'draws':dr}

# ---------------- ENCODE & FEATURES ----------------
le = LabelEncoder()
le.fit(pd.concat([all_df['HomeTeam'], all_df['AwayTeam']]).astype(str))

def safe_stat(team, key):
    if team in team_summary_df.index:
        return float(team_summary_df.loc[team, key])
    return 0.0

feature_rows = []
labels = []
sample_weights = []

for _, r in all_df.iterrows():
    h = str(r['HomeTeam']); a = str(r['AwayTeam'])
    h_id = int(le.transform([h])[0]); a_id = int(le.transform([a])[0])
    league = r['__league'] if '__league' in r else 'PL'
    sy = int(r['__season_year']) if '__season_year' in r and not pd.isna(r['__season_year']) else max_year
    base_w = PL_BASE_WEIGHT if league=='PL' else CH_BASE_WEIGHT
    denom = (max_year - min_year) if (max_year is not None and min_year is not None and max_year!=min_year) else 1
    recency = (sy - min_year)/denom if (min_year is not None and max_year is not None) else 0.0
    recency = float(max(0.0, min(1.0, recency)))
    sample_w = base_w * (1.0 + RECENCY_BOOST_MAX * recency)
    h2h = h2h_stats(all_df,h,a)

    feat = [
        h_id, a_id,
        1 if league=='PL' else 0,
        recency,
        safe_stat(h,'home_goals_per_game'),
        safe_stat(a,'away_conceded_per_game'),
        safe_stat(h,'xg_per_game'),
        safe_stat(a,'xg_per_game'),
        safe_stat(h,'recent_form'),
        safe_stat(a,'recent_form'),
        h2h['matches'], h2h['home_wins'], h2h['away_wins'], h2h['draws'],
        safe_stat(h,'promoted_recent'),
        safe_stat(a,'promoted_recent'),
        safe_stat(h,'pl_experience_ratio'),
        safe_stat(a,'pl_experience_ratio')
    ]
    feature_rows.append(feat)

    gh = int(r['FTHG']); ga = int(r['FTAG'])
    labels.append(1 if gh>ga else 2 if gh<ga else 0)
    sample_weights.append(sample_w)

X = np.array(feature_rows)
y = np.array(labels)
sample_weights = np.array(sample_weights)

# ---------------- TRAIN / CALIBRATE MODEL ----------------
X_train, X_test, y_train, y_test, sw_train, sw_test = train_test_split(
    X, y, sample_weights, test_size=0.2, random_state=42, stratify=y
)

base_clf = HistGradientBoostingClassifier(max_iter=400, random_state=42)
clf = CalibratedClassifierCV(base_clf, cv=5, method='isotonic')
clf.fit(X_train, y_train, sample_weight=sw_train)

y_pred = clf.predict(X_test)
print(f"Model Test Accuracy: {accuracy_score(y_test,y_pred)*100:.2f}%\n")

# ---------------- SCORE HELPERS (with promotion effect) ----------------
def expected_goals(home, away, recency_factor=1.0):
    # base attack/defense strength relative to league averages
    home_attack = safe_stat(home,'home_goals_per_game') / max(1e-6, avg_home_goals)
    away_def = safe_stat(away,'away_conceded_per_game') / max(1e-6, avg_away_goals)
    away_attack = safe_stat(away,'away_goals_per_game') / max(1e-6, avg_away_goals)
    home_def = safe_stat(home,'home_conceded_per_game') / max(1e-6, avg_home_goals)

    # recency adjustment
    home_recent = safe_stat(home,'recent_form')
    away_recent = safe_stat(away,'recent_form')
    recent_adj = 1.0 + RECENT_FORM_FACTOR * (home_recent - away_recent)

    # promotion adjustments
    home_prom = bool(safe_stat(home,'promoted_recent') > 0.5)
    away_prom = bool(safe_stat(away,'promoted_recent') > 0.5)

    # pl experience effects (0..1)
    home_pl_exp = safe_stat(home,'pl_experience_ratio')
    away_pl_exp = safe_stat(away,'pl_experience_ratio')

    # baseline expected goals
    exp_home = avg_home_goals * home_attack * away_def * HOME_ADV * recent_adj * recency_factor
    exp_away = avg_away_goals * away_attack * home_def * (1.0/HOME_ADV) * (2.0 - recent_adj) * recency_factor

    # apply promotion penalty when team is recently promoted and opponent has more PL experience
    if home_prom and (home_pl_exp < away_pl_exp):
        exp_home *= PROMOTED_ATTACK_MULT
        exp_away *= PROMOTED_VS_PL_BOOST
    if away_prom and (away_pl_exp < home_pl_exp):
        exp_away *= PROMOTED_ATTACK_MULT
        exp_home *= PROMOTED_VS_PL_BOOST

    exp_home = float(max(0.05, min(5.0, exp_home)))
    exp_away = float(max(0.02, min(4.5, exp_away)))
    return exp_home, exp_away

def score_probability_matrix(lambda_h, lambda_a, max_goals=MAX_GOALS):
    mat = np.zeros((max_goals+1, max_goals+1))
    for i in range(max_goals+1):
        for j in range(max_goals+1):
            mat[i,j] = poisson.pmf(i, lambda_h) * poisson.pmf(j, lambda_a)
    mat = mat / mat.sum()
    return mat

def outcome_index(i,j):
    if i==j: return 0
    return 1 if i>j else 2

# ---------------- FINAL PREDICTION ----------------
def build_feat_for_match(home, away):
    h_id = int(le.transform([home])[0]); a_id = int(le.transform([away])[0])
    cond_pl_home = ((all_df['HomeTeam'] == home) | (all_df['AwayTeam'] == home)) & (all_df['__league'] == 'PL')
    cond_pl_away = ((all_df['HomeTeam'] == away) | (all_df['AwayTeam'] == away)) & (all_df['__league'] == 'PL')
    league_flag = 1 if (cond_pl_home.sum() + cond_pl_away.sum()) > 0 else 0
    recency_factor = 1.0
    h2h = h2h_stats(all_df, home, away)
    feat = [
        h_id, a_id, league_flag, recency_factor,
        safe_stat(home,'home_goals_per_game'),
        safe_stat(away,'away_conceded_per_game'),
        safe_stat(home,'xg_per_game'), safe_stat(away,'xg_per_game'),
        safe_stat(home,'recent_form'), safe_stat(away,'recent_form'),
        h2h['matches'], h2h['home_wins'], h2h['away_wins'], h2h['draws'],
        safe_stat(home,'promoted_recent'), safe_stat(away,'promoted_recent'),
        safe_stat(home,'pl_experience_ratio'), safe_stat(away,'pl_experience_ratio')
    ]
    return np.array(feat).reshape(1,-1), h2h

def predict_match_realistic(home, away, top_n_scores=4):
    home = name_map.get(home, home)
    away = name_map.get(away, away)
    if home not in le.classes_ or away not in le.classes_:
        return None

    feat, h2h = build_feat_for_match(home, away)
    ml_probs = clf.predict_proba(feat)[0]  # draw, home, away

    lambda_h, lambda_a = expected_goals(home, away, recency_factor=1.0)
    mat = score_probability_matrix(lambda_h, lambda_a, max_goals=MAX_GOALS)

    # poisson outcome vector
    poisson_out = np.zeros(3)
    poisson_out[0] = np.sum(np.diag(mat))
    poisson_out[1] = np.sum(np.tril(mat, -1))
    poisson_out[2] = np.sum(np.triu(mat, 1))

    final_vec = BLEND_ALPHA * ml_probs + (1.0 - BLEND_ALPHA) * poisson_out
    final_vec = final_vec / final_vec.sum()

    # superiority and margin boosting
    sorted_idx = np.argsort(final_vec)[::-1]
    best_idx = sorted_idx[0]
    second_idx = sorted_idx[1]
    superiority = float(final_vec[best_idx] - final_vec[second_idx])

    adjusted = np.zeros_like(mat)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            base_p = mat[i,j]
            out_idx = outcome_index(i,j)
            outcome_weight = final_vec[out_idx]
            margin = abs(i - j)
            margin_boost = 1.0 + (superiority * (margin / MAX_GOALS) * MARGIN_BOOST_FACTOR)
            adjusted[i,j] = base_p * outcome_weight * margin_boost

    total = adjusted.sum() if adjusted.sum()>0 else 1.0
    adjusted = adjusted / total

    flat = [ ((i,j), adjusted[i,j]) for i in range(adjusted.shape[0]) for j in range(adjusted.shape[1]) ]
    flat.sort(key=lambda x: x[1], reverse=True)
    top_scores = flat[:top_n_scores]

    # final outcome probs from adjusted top scores
    draw_p = sum(v for (s,v) in flat if s[0]==s[1])
    home_p = sum(v for (s,v) in flat if s[0]>s[1])
    away_p = sum(v for (s,v) in flat if s[0]<s[1])
    final_out_vec = np.array([draw_p, home_p, away_p])
    if final_out_vec.sum() > 0:
        final_out_vec = final_out_vec / final_out_vec.sum()

    best_out_idx = int(np.argmax(final_out_vec))
    label_map = {0:'Draw', 1: f"{home} Win", 2: f"{away} Win"}
    best_label = label_map[best_out_idx]
    best_conf = float(final_out_vec[best_out_idx] * 100)

    # choose a best score that matches best_label when possible
    best_score = top_scores[0][0] if top_scores else (int(round(lambda_h)), int(round(lambda_a)))
    if outcome_index(best_score[0], best_score[1]) != best_out_idx:
        for sc, p in top_scores:
            if outcome_index(sc[0], sc[1]) == best_out_idx:
                best_score = sc
                break

    total_top = sum(p for _, p in top_scores) or 1.0
    top_list = [ (f"{s[0]} : {s[1]}", float(p/total_top*100)) for s,p in top_scores ]

    return {
        'home': home,
        'away': away,
        'outcome_label': best_label,
        'confidence_pct': best_conf,
        'final_probs': {'draw': final_out_vec[0], 'home': final_out_vec[1], 'away': final_out_vec[2]},
        'expected_goals': (lambda_h, lambda_a),
        'top_score': best_score,
        'top_scores': top_list,
        'promoted_home': bool(team_summary_df.loc[home,'promoted_recent']) if home in team_summary_df.index else False,
        'promoted_away': bool(team_summary_df.loc[away,'promoted_recent']) if away in team_summary_df.index else False
    }

# ---------------- PRINT ----------------
matches = [
    ("Liverpool","Bournemouth"),
    ("Aston Villa","Newcastle"),
    ("Brighton","Fulham"),
    ("Sunderland","West Ham"),
    ("Tottenham","Burnley"),
    ("Wolves","Man City"),
    ("Chelsea","Crystal Palace"),
    ("Nottingham Forest","Brentford"),
    ("Man United","Arsenal"),
    ("Leeds","Everton")
]

for home, away in matches:
    out = predict_match_realistic(home, away, top_n_scores=4)
    print("----------------------------------------------------------------------")
    if out is None:
        print(f"{home} vs {away}")
        print("No prediction: team missing from training data.")
        continue
    # extra note if promoted
    prom_note = []
    if out['promoted_home']: prom_note.append(f"{out['home']} promoted_recent")
    if out['promoted_away']: prom_note.append(f"{out['away']} promoted_recent")
    print(f"{out['home']} vs {out['away']}")
    if prom_note:
        print("Note:", "; ".join(prom_note))
    print("Most Likely Result:", out['outcome_label'])
    sc = out['top_score']
    print(f"correct score {sc[0]} : {sc[1]}")
    print()
    print(f"----({out['confidence_pct']:.1f}% confidence)")
    print()
    p = out['final_probs']
    print(f"Probability - Draw: {p['draw']*100:.1f}%, {out['home']} Win: {p['home']*100:.1f}%, {out['away']} Win: {p['away']*100:.1f}%")
    print("Top scorelines:")
    for s_text, s_prob in out['top_scores']:
        print(f"  {s_text} ({s_prob:.1f}%)")
print("----------------------------------------------------------------------")
