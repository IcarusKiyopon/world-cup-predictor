import pandas as pd

print("⚙️ Refining Master Feature Matrix...")

try:
    # 1. Load the tactical team stats
    teams = pd.read_csv("data/male_teams.csv")
    teams_24 = teams[teams['fifa_version'] == 24].copy()
    
    # We drop the NaN build_up column and keep the core numeric stats
    team_features = teams_24[['team_name', 'overall', 'attack', 'midfield', 'defence', 'international_prestige']]
    
    # 2. Fix the Mismatched Country Names (Entity Resolution)
    name_mapping = {
        "United States": "USA",
        "Korea Republic": "South Korea",
        "IR Iran": "Iran",
        "Côte d'Ivoire": "Ivory Coast",
        "China PR": "China"
    }
    # This searches the 'team_name' column and replaces the EA names with the ELO names
    team_features.loc[:, 'team_name'] = team_features['team_name'].replace(name_mapping)
    
    # 3. Load ELO ratings
    elo = pd.read_csv("data/eloratings.csv")
    latest_elo = elo.sort_values('date').groupby('team').tail(1)[['team', 'rating']]
    
    # 4. The Magic Inner Join
    master_teams = pd.merge(team_features, latest_elo, left_on='team_name', right_on='team', how='inner')
    master_teams = master_teams.drop(columns=['team'])
    
    # 5. Save the perfectly clean data
    master_teams.to_csv("data/master_team_features.csv", index=False)
    
    print("✅ Successfully built master_team_features.csv!")
    print(f"Total World Cup teams successfully mapped: {len(master_teams)}")
    print("\nHere is your clean, ML-ready training data:")
    print(master_teams.head())

except Exception as e:
    print(f"❌ Error: {e}")