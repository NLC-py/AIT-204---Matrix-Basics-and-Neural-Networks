import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.graph_objects as go
import plotly.express as px
from mlp_network import MLPNeuralNetwork, prepare_data_for_mlp
from team_selection import select_optimal_team, evaluate_team_balance

# Page configuration
st.set_page_config(
    page_title="NBA Team Optimizer - MLP Neural Network",
    page_icon="🏀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #FF6B35;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        font-weight: bold;
        color: #004E89;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .player-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 1rem;
        margin: 1rem 0;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

def load_data():
    # Load all necessary data
    try:
        player_pool = pd.read_csv('player_pool_9000_9099.csv')
        optimal_team = pd.read_csv('optimal_team.csv')
        player_pool_predictions = pd.read_csv('player_pool_with_predictions.csv')
        return player_pool, optimal_team, player_pool_predictions
    except FileNotFoundError:
        st.error("Data files not found. Please ensure all CSV files are in the app directory.")
        return None, None, None

def load_model():
    # Load the trained MLP model
    try:
        with open('mlp_trained_model.pkl', 'rb') as f:
            model_data = pickle.load(f)
        return model_data
    except FileNotFoundError:
        st.error("Model file not found. Please ensure mlp_trained_model.pkl is in the app directory.")
        return None

def plot_position_distribution(player_pool_predictions):
    # Plot position distribution in player pool
    position_counts = player_pool_predictions['position_name'].value_counts()

    fig = px.bar(
        x=position_counts.index,
        y=position_counts.values,
        labels={'x': 'Position', 'y': 'Number of Players'},
        title='Position Distribution in Player Pool',
        color=position_counts.values,
        color_continuous_scale='Blues'
    )
    
    fig.update_layout(height=400, showlegend=False)
    return fig

def plot_mlp_architecture():
    # Visualize MLP architecture
    fig = go.Figure()
    
    # Define layers
    layers = {
        'Input': 11,
        'Hidden 1': 64,
        'Hidden 2': 32,
        'Hidden 3': 16,
        'Output': 5
    }
    
    layer_names = list(layers.keys())
    layer_sizes = list(layers.values())
    
    # Create bar chart
    fig = go.Figure(data=[
        go.Bar(
            x=layer_names,
            y=layer_sizes,
            text=layer_sizes,
            textposition='auto',
            marker_color=['#FF6B35', '#004E89', '#004E89', '#004E89', '#1A936F']
        )
    ])
    
    fig.update_layout(
        title='MLP Neural Network Architecture',
        xaxis_title='Layer',
        yaxis_title='Number of Neurons',
        height=400,
        showlegend=False
    )
    
    return fig

def plot_player_stats_comparison(team_df):
    # Compare player statistics
    stats = ['pts', 'reb', 'ast']
    
    fig = go.Figure()
    
    for stat in stats:
        fig.add_trace(go.Bar(
            name=stat.upper(),
            x=team_df['player_name'],
            y=team_df[stat],
        ))
    
    fig.update_layout(
        title='Player Statistics Comparison',
        xaxis_title='Player',
        yaxis_title='Per Game Average',
        barmode='group',
        height=400
    )
    
    return fig

def main():
    # Header
    st.markdown('<div class="main-header">🏀 NBA OPTIMAL TEAM SELECTOR</div>', unsafe_allow_html=True)
    st.markdown('<div style="text-align: center; margin-bottom: 2rem;">Using Deep Learning MLP Neural Network</div>', unsafe_allow_html=True)
    
    # Load data and model
    player_pool, optimal_team, player_pool_predictions = load_data()
    model_data = load_model()
    
    if player_pool is None or model_data is None:
        st.stop()
    
    # Sidebar
    with st.sidebar:
        st.image("https://cdn-icons-png.flaticon.com/512/889/889456.png", width=100)
        st.title("Navigation")
        
        page = st.radio(
            "Select Page",
            ["🏠 Overview", "🧠 Neural Network", "👥 Optimal Team", "📊 Analytics"]
        )
        
        st.markdown("---")
        st.markdown("### About")
        st.info("""
        This application uses a custom-built Multi-Layer Perceptron (MLP) neural network 
        to classify NBA players by position and select an optimal 5-player team.
        
        **Player Pool**: Rows 9000-9099 (100 players) 
        **Seasons**: 2015-16, 2016-17  
        """)
    
    # Main content based on selected page
    if page == "🏠 Overview":
        show_overview_page(player_pool, optimal_team, model_data)
    elif page == "🧠 Neural Network":
        show_neural_network_page(model_data, player_pool)
    elif page == "👥 Optimal Team":
        show_optimal_team_page(optimal_team)
    else:
        show_analytics_page(optimal_team, player_pool_predictions)

def show_overview_page(player_pool, optimal_team, model_data):
    
    # Quick team preview
    st.markdown('<div class="sub-header">🏆 The Optimal Team</div>', unsafe_allow_html=True)
    
    for _, player in optimal_team.iterrows():
        with st.container():
            col1, col2, col3, col4 = st.columns([2, 1, 1, 1])
            
            with col1:
                st.markdown(f"### {player['player_name']}")
                st.caption(f"{player['position_name']} | Age: {player['age']}")
            
            with col2:
                st.metric("PPG", f"{player['pts']:.1f}")
            
            with col3:
                st.metric("RPG", f"{player['reb']:.1f}")
            
            with col4:
                st.metric("APG", f"{player['ast']:.1f}")
    
    st.markdown("---")
    
    # Methodology
    st.markdown('<div class="sub-header">📋 Methodology</div>', unsafe_allow_html=True)
    
    st.markdown("""
    #### Optimal Team Definition
    
    An optimal team requires variety in player skills and positions:
    
    - **Point Guard (PG)**: Primary ball handler and playmaker, high assists
    - **Shooting Guard (SG)**: Perimeter scorer, strong shooting ability
    - **Small Forward (SF)**: Versatile player, balanced offensive and defensive skills
    - **Power Forward (PF)**: Interior presence, rebounding and mid-range scoring
    - **Center (C)**: Dominant rebounder, rim protector, and paint scorer
    
    Players are evaluated on:
    1. **Offensive Production**: Points, assists, shooting efficiency
    2. **Defensive/Rebounding**: Rebounds, defensive metrics
    3. **Versatility**: Ability to contribute in multiple areas
    4. **Physical Attributes**: Height, weight appropriate for position
    5. **Experience**: Age and veteran presence
    """)

def show_neural_network_page(model_data, player_pool):
    st.markdown('<div class="sub-header">🧠 Multi-Layer Perceptron Architecture</div>', unsafe_allow_html=True)

    # Network details
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Network Architecture")
        st.code("""
Input Layer:     11 neurons
                 ↓
Hidden Layer 1:  64 neurons (ReLU)
                 ↓
Hidden Layer 2:  32 neurons (ReLU)
                 ↓
Hidden Layer 3:  16 neurons (ReLU)
                 ↓
Output Layer:    5 neurons (Softmax)
        """)
        
        st.markdown("**Total Parameters**: 3,461")
    
    with col2:
        st.markdown("#### Input Features (11)")
        features = model_data['feature_names']
        for i, feature in enumerate(features, 1):
            st.write(f"{i}. **{feature}**")
    
    st.markdown("---")
    
    # Training process
    st.markdown("#### Training Process")
    
    st.markdown("""
    **1. Forward Propagation**
    - Input features are fed through the network
    - Each hidden layer applies: `activation = ReLU(weights @ inputs + bias)`
    - Output layer applies Softmax for probability distribution
    
    **2. Loss Calculation**
    - Cross-entropy loss: `L = -Σ(y_true * log(y_pred))`
    - Measures difference between predicted and actual positions
    
    **3. Backpropagation**
    - Calculate gradients: `∂L/∂w` for each weight
    - Use chain rule to propagate error backward
    - Compute gradient for each layer
    
    **4. Weight Update**
    - Update weights: `w_new = w_old - learning_rate * gradient`
    - Repeat for multiple epochs until convergence
    """)
    
    # Performance metrics
    st.markdown("#### Model Performance")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Training Accuracy", "98.75%")
    
    with col2:
        st.metric("Validation Accuracy", "70%")
    
    with col3:
        st.metric("Training Epochs", "150")
    
    st.markdown("---")
    
    # Activation functions
    st.markdown("#### Activation Functions")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**ReLU (Hidden Layers)**")
        st.latex(r"f(x) = \max(0, x)")
        st.write("Introduces non-linearity while avoiding vanishing gradient problem")
    
    with col2:
        st.markdown("**Softmax (Output Layer)**")
        st.latex(r"f(x_i) = \frac{e^{x_i}}{\sum_{j} e^{x_j}}")
        st.write("Converts outputs to probability distribution over 5 positions")

def show_optimal_team_page(optimal_team):
    st.markdown('<div class="sub-header">👥 Optimal Team Roster</div>', unsafe_allow_html=True)
    
    # Detailed player cards
    st.markdown("### Player Details")
    
    for idx, player in optimal_team.iterrows():
        with st.expander(f"⭐ {player['player_name']} - {player['position_name']}", expanded=True):
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown("#### Basic Info")
                st.write(f"**Team**: {player['team_abbreviation']}")
                st.write(f"**Age**: {player['age']} years")
                st.write(f"**Height**: {player['player_height']:.0f} cm")
                st.write(f"**Weight**: {player['player_weight']:.1f} kg")
            
            with col2:
                st.markdown("#### Statistics")
                st.write(f"**Points**: {player['pts']:.1f} PPG")
                st.write(f"**Rebounds**: {player['reb']:.1f} RPG")
                st.write(f"**Assists**: {player['ast']:.1f} APG")
                st.write(f"**Games Played**: {player['gp']}")
            
            with col3:
                st.markdown("#### Advanced Metrics")
                st.write(f"**True Shooting %**: {player['ts_pct']:.3f}")
                st.write(f"**Net Rating**: {player['net_rating']:.1f}")
                st.write(f"**Usage Rate**: {player['usg_pct']:.3f}")
                st.write(f"**Overall Rating**: {player['overall_rating']:.3f}")
    
    # Team statistics
    st.markdown("---")
    st.markdown("### Team Statistics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total PPG", f"{optimal_team['pts'].sum():.1f}")
        st.metric("Avg TS%", f"{optimal_team['ts_pct'].mean():.3f}")
    
    with col2:
        st.metric("Total RPG", f"{optimal_team['reb'].sum():.1f}")
        st.metric("Avg Net Rating", f"{optimal_team['net_rating'].mean():.1f}")
    
    with col3:
        st.metric("Total APG", f"{optimal_team['ast'].sum():.1f}")
        st.metric("Avg Height", f"{optimal_team['player_height'].mean():.0f} cm")
    
    with col4:
        st.metric("Avg Age", f"{optimal_team['age'].mean():.1f}")
        st.metric("Team Rating", f"{optimal_team['overall_rating'].mean():.3f}")

def show_analytics_page(optimal_team, player_pool_predictions):
    st.markdown('<div class="sub-header">📊 Analytics</div>', unsafe_allow_html=True)
    
    # Player stats comparison
    st.plotly_chart(plot_player_stats_comparison(optimal_team), use_container_width=True)
    
    # Position distribution
    st.plotly_chart(plot_position_distribution(player_pool_predictions), use_container_width=True)
    
    # Team evaluation
    evaluation = evaluate_team_balance(optimal_team)

    st.markdown("#### Team Leaders")
    st.write(f"🏀 **Scoring**: {evaluation['scoring_leader']} ({evaluation['primary_scorer_pts']:.1f} PPG)")
    st.write(f"🎯 **Rebounding**: {evaluation['rebounding_leader']}")
    st.write(f"🤝 **Playmaking**: {evaluation['primary_playmaker']}")
    st.write(f"⚡ **Efficiency**: {evaluation['most_efficient']}")
    
    # Detailed statistics table
    st.markdown("---")
    st.markdown("### Complete Statistics")
    
    display_cols = ['player_name', 'position_name', 'age', 'pts', 'reb', 'ast', 
                   'ts_pct', 'usg_pct', 'net_rating', 'overall_rating']
    
    st.dataframe(
        optimal_team[display_cols].style.highlight_max(axis=0, subset=['pts', 'reb', 'ast']),
        use_container_width=True
    )

if __name__ == "__main__":
    main()
