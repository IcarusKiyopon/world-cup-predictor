import pandas as pd

print("🔍 Running deep inspection on player and team attributes...")

# Load just the headers of the player and team files to save memory
players_sample = pd.read_csv("data/male_players.csv", nrows=1)
teams_sample = pd.read_csv("data/male_teams.csv", nrows=1)

print("\n🌍 INFRASTRUCTURE CHECK:")
# Let's find any columns in the player file that help us identify their country
nation_columns = [col for col in players_sample.columns if 'nation' in col.lower() or 'team' in col.lower()]
print("Player columns related to Country/Team:")
print(nation_columns)

print("\n📋 TACTICAL TEAMS FILE COLUMNS:")
# Let's see what attributes the teams file gives us
print(list(teams_sample.columns))