import pandas as pd

print("⏳ Generating Training Data from Historical Matches...")

try:
    # 1. Load the files
    matches = pd.read_csv("data/results.csv")
    master_teams = pd.read_csv("data/master_team_features.csv")
    
    # Create a list of our 26 elite AI-mapped teams
    elite_teams = master_teams['team_name'].tolist()
    
    # 2. Filter the matches
    # We only want modern matches (e.g., from 2015 onwards) to match current tactical profiles
    matches['date'] = pd.to_datetime(matches['date'])
    modern_matches = matches[matches['date'].dt.year >= 2015]
    
    # Only keep matches where BOTH teams are in our elite 26
    training_matches = modern_matches[
        (modern_matches['home_team'].isin(elite_teams)) & 
        (modern_matches['away_team'].isin(elite_teams))
    ].copy()
    
    # 3. Merge Home Team Features
    train_df = pd.merge(
        training_matches, 
        master_teams, 
        left_on='home_team', right_on='team_name', how='inner'
    )
    # Rename columns so we know they belong to the HOME team
    train_df = train_df.rename(columns={
        'overall': 'home_overall',
        'attack': 'home_attack',
        'midfield': 'home_midfield',
        'defence': 'home_defence',
        'international_prestige': 'home_prestige',
        'rating': 'home_elo'
    })
    train_df = train_df.drop(columns=['team_name'])
    
    # 4. Merge Away Team Features
    train_df = pd.merge(
        train_df, 
        master_teams, 
        left_on='away_team', right_on='team_name', how='inner'
    )
    # Rename columns so we know they belong to the AWAY team
    train_df = train_df.rename(columns={
        'overall': 'away_overall',
        'attack': 'away_attack',
        'midfield': 'away_midfield',
        'defence': 'away_defence',
        'international_prestige': 'away_prestige',
        'rating': 'away_elo'
    })
    train_df = train_df.drop(columns=['team_name'])
    
    # 5. Keep only the columns the Machine Learning model needs
    final_features = train_df[[
        'home_team', 'away_team', 
        'home_score', 'away_score',
        'home_overall', 'home_attack', 'home_midfield', 'home_defence', 'home_prestige', 'home_elo',
        'away_overall', 'away_attack', 'away_midfield', 'away_defence', 'away_prestige', 'away_elo'
    ]]
    
    # Save the dataset!
    final_features.to_csv("data/training_data.csv", index=False)
    
    print(f"✅ Successfully created training dataset with {len(final_features)} high-tier matches!")
    print("\nHere is what the AI will learn from:")
    print(final_features.head())

except Exception as e:
    print(f"❌ Error: {e}")