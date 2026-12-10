
# House Price Prediction Using Artificial Neural Network (ANN)

## Objective
To develop an Artificial Neural Network model that predicts house prices using the California Housing dataset.

## Dataset
- California Housing dataset
- 20,640 samples
- 8 input features
- Target: Median house value (in units of $100,000)

## Technologies Used
- Python
- TensorFlow / Keras
- NumPy and Pandas
- Matplotlib
- Scikit-learn

## ANN Architecture
- Input layer: 8 features
- Hidden layer 1: 128 neurons, ReLU
- Hidden layer 2: 64 neurons, ReLU
- Hidden layer 3: 32 neurons, ReLU
- Output layer: 1 neuron, Linear activation

## Training Configuration
- Optimizer: Adam
- Learning rate: 0.001
- Loss function: Mean Squared Error
- Batch size: 32
- Maximum epochs: 50
- Early stopping: Enabled

## Results

| Metric | Value |
|---|---:|
| Test Loss (MSE) | 0.2841 |
| MAE | 0.3472 |
| MSE | 0.2841 |
| RMSE | 0.5330 |
| R² Score | 0.7832 |

## Output Files
- `loss_graph.png`
- `actual_vs_predicted.png`
- `residual_plot.png`
- `metrics.txt`
- `sample_predictions.csv`

## Saved Models
- `house_price_ann.keras`
- `standard_scaler.pkl`

## Conclusion
The ANN model successfully predicts median house values using the California Housing dataset. It achieved an R² score of 0.7832, explaining approximately 78.32% of the variance in the test data.
