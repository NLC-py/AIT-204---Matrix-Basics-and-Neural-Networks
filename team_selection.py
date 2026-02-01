import numpy as np
import pandas as pd
import pickle
from mlp_network import MLPNeuralNetwork

def select_optimal_team(player_pool_df, mlp_model, scaler, feature_names, position_names):
    """
    Create an optimal 5-player basketball team using the trained MLP
    
    Optimal Team Definition:
    - 1 Point Guard (PG): High assists, good ball handling
    - 1 Shooting Guard (SG): High scoring, perimeter shooting
    - 1 Small Forward (SF): Versatile, balanced stats
    - 1 Power Forward (PF): Rebounding, interior presence
    - 1 Center (C): Shot blocking, dominant rebounding
    
    Selection Criteria:
    1. Use MLP to classify each player's best position
    2. For each position, select the player with:
       - Highest overall rating (combination of pts, reb, ast, efficiency)
       - Age (experience) and athleticism balance
    
    Files:
        player_pool_df: DataFrame with player statistics
        mlp_model: Trained MLP neural network
        scaler: Feature scaler used during training
        feature_names: List of feature names
        position_names: List of position names
    """
    
    # Prepare features for all players
    df_features = player_pool_df[feature_names].copy()
    df_features = df_features.fillna(df_features.median())
    X = scaler.transform(df_features.values)
    
    # Get position predictions and probabilities
    predictions, probabilities = mlp_model.predict(X)
    
    # Add predictions to dataframe
    player_pool_df['predicted_position'] = predictions
    player_pool_df['position_name'] = [position_names[p] for p in predictions]
    
    # Add position probabilities
    for i, pos in enumerate(position_names):
        player_pool_df[f'{pos}_prob'] = probabilities[:, i]
    
    # Calculate overall player rating
    # Normalized weighted combination of key stats
    player_pool_df['overall_rating'] = (
        0.30 * (player_pool_df['pts'] / player_pool_df['pts'].max()) +
        0.20 * (player_pool_df['reb'] / player_pool_df['reb'].max()) +
        0.20 * (player_pool_df['ast'] / player_pool_df['ast'].max()) +
        0.15 * player_pool_df['ts_pct'] +
        0.10 * ((player_pool_df['net_rating'] - player_pool_df['net_rating'].min()) / 
                (player_pool_df['net_rating'].max() - player_pool_df['net_rating'].min())) +
        0.05 * (1 - (player_pool_df['age'] - player_pool_df['age'].min()) / 
                (player_pool_df['age'].max() - player_pool_df['age'].min()))
    )
    
    # Select best player for each position
    optimal_team = []
    selected_indices = []
    
    for pos_idx, pos_name in enumerate(position_names):
        # Get all players predicted for this position
        position_players = player_pool_df[player_pool_df['predicted_position'] == pos_idx].copy()
        
        if len(position_players) == 0:
            # If no players in this position, get player with highest probability for this position
            position_players = player_pool_df.copy()
            position_players = position_players[~position_players.index.isin(selected_indices)]
            position_players = position_players.sort_values(f'{pos_name}_prob', ascending=False)
        else:
            # Filter out already selected players
            position_players = position_players[~position_players.index.isin(selected_indices)]
        
        if len(position_players) > 0:
            # Select player with highest overall rating
            best_player_idx = position_players['overall_rating'].idxmax()
            best_player = position_players.loc[best_player_idx]
            
            optimal_team.append(best_player)
            selected_indices.append(best_player_idx)
    
    # Create team dataframe
    team_df = pd.DataFrame(optimal_team)
    
    # Calculate team statistics
    team_stats = {
        'total_points': team_df['pts'].sum(),
        'total_rebounds': team_df['reb'].sum(),
        'total_assists': team_df['ast'].sum(),
        'avg_age': team_df['age'].mean(),
        'avg_height': team_df['player_height'].mean(),
        'avg_ts_pct': team_df['ts_pct'].mean(),
        'avg_net_rating': team_df['net_rating'].mean(),
        'team_overall_rating': team_df['overall_rating'].mean(),
        'offensive_balance': team_df['pts'].std(),  # Lower is more balanced
        'size_advantage': team_df['player_height'].mean() - 200.0,  # Compared to avg ~200cm
        'experience_level': 'Veteran' if team_df['age'].mean() > 28 else 
                           'Mixed' if team_df['age'].mean() > 25 else 'Young'
    }
    
    return team_df, team_stats, player_pool_df


def evaluate_team_balance(team_df):
    # Evaluate the balance and strengths of the selected team

    evaluation = {}
    
    # Scoring distribution
    evaluation['scoring_leader'] = team_df.loc[team_df['pts'].idxmax(), 'player_name']
    evaluation['primary_scorer_pts'] = team_df['pts'].max()
    evaluation['secondary_scoring'] = team_df['pts'].nlargest(3).mean()
    
    # Rebounding
    evaluation['rebounding_leader'] = team_df.loc[team_df['reb'].idxmax(), 'player_name']
    evaluation['total_rebounds_pg'] = team_df['reb'].sum()
    
    # Playmaking
    evaluation['primary_playmaker'] = team_df.loc[team_df['ast'].idxmax(), 'player_name']
    evaluation['total_assists_pg'] = team_df['ast'].sum()
    
    # Efficiency
    evaluation['most_efficient'] = team_df.loc[team_df['ts_pct'].idxmax(), 'player_name']
    evaluation['team_ts_pct'] = team_df['ts_pct'].mean()
    
    # Team chemistry score (balanced contribution)
    pts_std = team_df['pts'].std()
    reb_std = team_df['reb'].std()
    ast_std = team_df['ast'].std()
    
    # Lower standard deviation = more balanced team
    evaluation['chemistry_score'] = 100 - (pts_std + reb_std + ast_std) * 2
    evaluation['chemistry_score'] = max(0, min(100, evaluation['chemistry_score']))
    
    # Strengths and weaknesses
    avg_pts = team_df['pts'].mean()
    avg_reb = team_df['reb'].mean()
    avg_ast = team_df['ast'].mean()
    
    strengths = []
    if avg_pts > 15:
        strengths.append("High Scoring")
    if avg_reb > 6:
        strengths.append("Strong Rebounding")
    if avg_ast > 3:
        strengths.append("Good Playmaking")
    if team_df['ts_pct'].mean() > 0.55:
        strengths.append("Efficient Shooting")
    
    evaluation['team_strengths'] = strengths if strengths else ["Balanced"]
    
    return evaluation


if __name__ == "__main__":
    # Load data and model
    player_pool = pd.read_csv('player_pool_9000_9099.csv')
    
    with open('mlp_trained_model.pkl', 'rb') as f:
        model_data = pickle.load(f)
    
    mlp = model_data['mlp']
    scaler = model_data['scaler']
    feature_names = model_data['feature_names']
    position_names = model_data['position_names']
    
    print("="*70)
    print("Optimal Team Selection")
    print("="*70)
    
    # Select optimal team
    optimal_team, team_stats, player_pool_with_predictions = select_optimal_team(
        player_pool, mlp, scaler, feature_names, position_names
    )
    
    print("\nOptimal Team Roster\n")
    print(optimal_team[['player_name', 'position_name', 'age', 'pts', 'reb', 'ast', 
                        'ts_pct', 'net_rating', 'overall_rating']].to_string(index=False))
    
    print("\n" + "="*70)
    print("Team Statistics")
    print("="*70)
    print(f"\nOffensive Power:")
    print(f"  Total Points per Game: {team_stats['total_points']:.1f}")
    print(f"  Total Assists per Game: {team_stats['total_assists']:.1f}")
    print(f"  Average True Shooting %: {team_stats['avg_ts_pct']:.3f}")
    
    print(f"\nRebounding & Defense:")
    print(f"  Total Rebounds per Game: {team_stats['total_rebounds']:.1f}")
    print(f"  Average Net Rating: {team_stats['avg_net_rating']:.2f}")
    
    print(f"\nTeam Composition:")
    print(f"  Average Age: {team_stats['avg_age']:.1f} years ({team_stats['experience_level']})")
    print(f"  Average Height: {team_stats['avg_height']:.1f} cm")
    print(f"  Team Overall Rating: {team_stats['team_overall_rating']:.3f}")
    
    # Evaluate team balance
    evaluation = evaluate_team_balance(optimal_team)
    
    print("\n" + "="*70)
    print("Team Evaluation")
    print("="*70)
    print(f"\nKey Players:")
    print(f"  Scoring Leader: {evaluation['scoring_leader']} ({evaluation['primary_scorer_pts']:.1f} PPG)")
    print(f"  Rebounding Leader: {evaluation['rebounding_leader']} ({optimal_team['reb'].max():.1f} RPG)")
    print(f"  Primary Playmaker: {evaluation['primary_playmaker']} ({optimal_team['ast'].max():.1f} APG)")
    print(f"  Most Efficient: {evaluation['most_efficient']} ({optimal_team['ts_pct'].max():.3f} TS%)")
    
    print(f"\nTeam Strengths: {', '.join(evaluation['team_strengths'])}")

    # Save results
    optimal_team.to_csv('optimal_team.csv', index=False)
    player_pool_with_predictions.to_csv('player_pool_with_predictions.csv', index=False)
    
    print("\nResults saved to optimal_team.csv")
