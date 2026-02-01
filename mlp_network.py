import numpy as np
import pandas as pd
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

class MLPNeuralNetwork:
    """
    Multi-Layer Perceptron (MLP) Neural Network for NBA Team Selection
    
    Architecture:
    - Input Layer: Player features (normalized statistics)
    - Hidden Layer 1: 64 neurons with ReLU activation
    - Hidden Layer 2: 32 neurons with ReLU activation  
    - Hidden Layer 3: 16 neurons with ReLU activation
    - Output Layer: 5 neurons with Softmax activation (one-hot encoding for 5 positions)
    """
    
    def __init__(self, input_size, hidden_sizes=[64, 32, 16], output_size=5, learning_rate=0.01):
        """
        Initialize the MLP with random weights and biases

        input_size: Number of input features
        hidden_sizes: List of hidden layer sizes
        output_size: Number of output classes (5 positions)
        learning_rate: Learning rate for gradient descent
        """
        self.learning_rate = learning_rate
        self.layers = []
        
        # Build network architecture
        layer_sizes = [input_size] + hidden_sizes + [output_size]
        
        # Initialize weights and biases for each layer
        self.weights = []
        self.biases = []
        
        for i in range(len(layer_sizes) - 1):
            # Xavier initialization for weights
            weight = np.random.randn(layer_sizes[i], layer_sizes[i+1]) * np.sqrt(2.0 / layer_sizes[i])
            bias = np.zeros((1, layer_sizes[i+1]))
            
            self.weights.append(weight)
            self.biases.append(bias)
        
        # Store the activations and pre-activations for backpropagation
        self.activations = []
        self.z_values = []
        
    def relu(self, z):
        # ReLU activation function
        return np.maximum(0, z)
    
    def relu_derivative(self, z):
        # Derivative of ReLU
        return (z > 0).astype(float)
    
    def softmax(self, z):
        # Softmax activation for output layer
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)
    
    def forward_propagation(self, X):
        """
        Forward propagate input through the network

        X: Input data (batch_size, input_features)
            
        Returns the output predictions (batch_size, output_size)
        """
        self.activations = [X]
        self.z_values = []
        
        # Forward through hidden layers with ReLU
        for i in range(len(self.weights) - 1):
            z = np.dot(self.activations[-1], self.weights[i]) + self.biases[i]
            self.z_values.append(z)
            a = self.relu(z)
            self.activations.append(a)
        
        # Output layer with Softmax
        z = np.dot(self.activations[-1], self.weights[-1]) + self.biases[-1]
        self.z_values.append(z)
        output = self.softmax(z)
        self.activations.append(output)
        
        return output
    
    def compute_loss(self, y_true, y_pred):
        """
        Compute cross-entropy loss

        y_true: Actual outcomes
        y_pred: Predicted probabilities
            
        This returns the average loss
        """
        m = y_true.shape[0]
        # Add small epsilon to prevent log(0)
        epsilon = 1e-8
        loss = -np.sum(y_true * np.log(y_pred + epsilon)) / m
        return loss
    
    def backpropagation(self, X, y_true):
        # Backpropagate error and compute gradients
        m = X.shape[0]
        
        # Initialize gradients
        weight_gradients = []
        bias_gradients = []
        
        # Output layer gradient (derivative of softmax + cross-entropy)
        delta = self.activations[-1] - y_true
        
        # Backpropagate through all layers
        for i in range(len(self.weights) - 1, -1, -1):
            # Compute gradients for current layer
            weight_grad = np.dot(self.activations[i].T, delta) / m
            bias_grad = np.sum(delta, axis=0, keepdims=True) / m
            
            weight_gradients.insert(0, weight_grad)
            bias_gradients.insert(0, bias_grad)
            
            # Propagate delta to previous layer (if not input layer)
            if i > 0:
                delta = np.dot(delta, self.weights[i].T) * self.relu_derivative(self.z_values[i-1])
        
        return weight_gradients, bias_gradients
    
    def update_weights(self, weight_gradients, bias_gradients):
        """
        Update weights and biases using gradient descent

        weight_gradients: Gradients for weights
        bias_gradients: Gradients for biases
        """
        for i in range(len(self.weights)):
            self.weights[i] -= self.learning_rate * weight_gradients[i]
            self.biases[i] -= self.learning_rate * bias_gradients[i]
    
    def train(self, X_train, y_train, X_val, y_val, epochs=1000, batch_size=32, verbose=True):
        """
        Train the neural network

        X_train: Training features
        y_train: Training labels (one-hot)
        X_val: Validation features
        y_val: Validation labels (one-hot)
        epochs: Number of training epochs
        batch_size: Mini-batch size
        verbose: Print training progress
            

        Returns the training history (specifically the losses and accuracies)
        """
        history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': []
        }
        
        n_samples = X_train.shape[0]
        n_batches = n_samples // batch_size
        
        for epoch in range(epochs):
            # Shuffle training data
            indices = np.random.permutation(n_samples)
            X_train_shuffled = X_train[indices]
            y_train_shuffled = y_train[indices]
            
            # Mini-batch gradient descent
            for batch in range(n_batches):
                start_idx = batch * batch_size
                end_idx = start_idx + batch_size
                
                X_batch = X_train_shuffled[start_idx:end_idx]
                y_batch = y_train_shuffled[start_idx:end_idx]
                
                # Forward propagation
                y_pred = self.forward_propagation(X_batch)
                
                # Backpropagation
                weight_grads, bias_grads = self.backpropagation(X_batch, y_batch)
                
                # Update weights
                self.update_weights(weight_grads, bias_grads)
            
            # Compute metrics every 50 epochs
            if epoch % 50 == 0 or epoch == epochs - 1:
                # Training metrics
                train_pred = self.forward_propagation(X_train)
                train_loss = self.compute_loss(y_train, train_pred)
                train_acc = self.accuracy(y_train, train_pred)
                
                # Validation metrics
                val_pred = self.forward_propagation(X_val)
                val_loss = self.compute_loss(y_val, val_pred)
                val_acc = self.accuracy(y_val, val_pred)
                
                history['train_loss'].append(train_loss)
                history['val_loss'].append(val_loss)
                history['train_acc'].append(train_acc)
                history['val_acc'].append(val_acc)
                
                if verbose:
                    print(f"Epoch {epoch}/{epochs} - "
                          f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} - "
                          f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
        
        return history
    
    def predict(self, X):
        """
        Make predictions using the trained network
        This returns the predicted class labels and probabilities
        """
        probabilities = self.forward_propagation(X)
        predictions = np.argmax(probabilities, axis=1)
        return predictions, probabilities
    
    def accuracy(self, y_true, y_pred):
        # Compute accuracy
        true_labels = np.argmax(y_true, axis=1)
        pred_labels = np.argmax(y_pred, axis=1)
        return np.mean(true_labels == pred_labels)


def prepare_data_for_mlp(player_pool_df):
    """
    Prepare NBA player data for MLP training
    
    This function:
    1. Selects relevant features
    2. Assigns position labels based on player characteristics
    3. Creates one-hot encoded labels
    4. Normalizes features
    
    Returns:
        X: Normalized features
        y: One-hot encoded position labels
        feature_names: Names of features used
        position_names: Names of positions
   """
    
    # Define position categories based on player characteristics:
    position_names = ['PG', 'SG', 'SF', 'PF', 'C']
    
    # Select relevant features for player characterization
    feature_cols = [
        'pts',          # Points per game
        'reb',          # Rebounds per game
        'ast',          # Assists per game
        'player_height', # Height in cm
        'player_weight', # Weight in kg
        'ts_pct',       # True shooting percentage
        'usg_pct',      # Usage percentage
        'ast_pct',      # Assist percentage
        'oreb_pct',     # Offensive rebound percentage
        'dreb_pct',     # Defensive rebound percentage
        'net_rating'    # Net rating
    ]
    
    # Create a copy and handle missing values
    df = player_pool_df[feature_cols].copy()
    df = df.fillna(df.median())
    
    # Assign positions based on player characteristics
    positions = []
    for _, player in player_pool_df.iterrows():
        # Extract key stats
        ast = player['ast']
        reb = player['reb']
        pts = player['pts']
        height = player['player_height']
        ast_pct = player['ast_pct']
        
        # Position assignment logic
        if ast_pct > 0.25 and height < 195:  # Point Guard
            positions.append(0)
        elif pts > 15 and height < 200 and reb < 5:  # Shooting Guard
            positions.append(1)
        elif height >= 195 and height < 208 and reb >= 4 and reb < 8:  # Small Forward
            positions.append(2)
        elif height >= 203 and reb >= 6:  # Power Forward/Center
            if height >= 210:  # Center
                positions.append(4)
            else:  # Power Forward
                positions.append(3)
        else:  # Default classification based on height
            if height < 190:
                positions.append(0)  # PG
            elif height < 200:
                positions.append(1)  # SG
            elif height < 206:
                positions.append(2)  # SF
            elif height < 213:
                positions.append(3)  # PF
            else:
                positions.append(4)  # C
    
    # Create encoded labels
    y = np.zeros((len(positions), 5))
    for i, pos in enumerate(positions):
        y[i, pos] = 1
    
    # Normalize features
    scaler = StandardScaler()
    X = scaler.fit_transform(df.values)
    
    return X, y, feature_cols, position_names, scaler, positions


if __name__ == "__main__":
    # Load player pool
    player_pool = pd.read_csv('player_pool_9000_9099.csv')
    
    print("Preparing data for MLP...")
    X, y, feature_names, position_names, scaler, positions = prepare_data_for_mlp(player_pool)
    
    print(f"\nInput features shape: {X.shape}")
    print(f"Output labels shape: {y.shape}")
    print(f"\nFeatures used: {feature_names}")
    print(f"Positions: {position_names}")
    
    # Position distribution
    unique, counts = np.unique(positions, return_counts=True)
    print("\nPosition distribution in data:")
    for pos_idx, count in zip(unique, counts):
        print(f"  {position_names[pos_idx]}: {count} players")
    
    # Split data
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print(f"\nTraining set size: {X_train.shape[0]}")
    print(f"Validation set size: {X_val.shape[0]}")
    
    # Create and train MLP
    print("\n" + "="*60)
    print("Building MLP neural network...")
    print("="*60)
    print("\nArchitecture:")
    print(f"  Input Layer: {X.shape[1]} neurons (player features)")
    print(f"  Hidden Layer 1: 64 neurons (ReLU activation)")
    print(f"  Hidden Layer 2: 32 neurons (ReLU activation)")
    print(f"  Hidden Layer 3: 16 neurons (ReLU activation)")
    print(f"  Output Layer: 5 neurons (Softmax activation - position probabilities)")
    print(f"\nTotal parameters: {X.shape[1]*64 + 64 + 64*32 + 32 + 32*16 + 16 + 16*5 + 5}")
    
    mlp = MLPNeuralNetwork(
        input_size=X.shape[1],
        hidden_sizes=[64, 32, 16],
        output_size=5,
        learning_rate=0.01
    )
    
    print("\n" + "="*60)
    print("Training the neural network...")
    print("="*60)
    
    history = mlp.train(
        X_train, y_train,
        X_val, y_val,
        epochs=150,
        batch_size=16,
        verbose=True
    )
    
    # Final predictions
    print("\n" + "="*60)
    print("Final Evaluation")
    print("="*60)
    
    train_pred, train_probs = mlp.predict(X_train)
    val_pred, val_probs = mlp.predict(X_val)
    
    train_acc = np.mean(train_pred == np.argmax(y_train, axis=1))
    val_acc = np.mean(val_pred == np.argmax(y_val, axis=1))
    
    print(f"\nFinal Training Accuracy: {train_acc:.4f}")
    print(f"Final Validation Accuracy: {val_acc:.4f}")
    
    # Save the model
    import pickle
    model_data = {
        'mlp': mlp,
        'scaler': scaler,
        'feature_names': feature_names,
        'position_names': position_names
    }
    
    with open('mlp_trained_model.pkl', 'wb') as f:
        pickle.dump(model_data, f)
    
    print("\nTrained model saved as mlp_trained_model.pkl")
