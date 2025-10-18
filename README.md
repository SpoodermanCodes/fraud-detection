# 🛡️ FraudGuard V2 - Credit Card Fraud Detection System

An advanced machine learning system for detecting fraudulent credit card transactions using multiple algorithms and a web-based dashboard.

## 🚀 Features

- **Multiple ML Models**: Logistic Regression, Random Forest, and XGBoost
- **Real-time Predictions**: Web-based dashboard for transaction analysis
- **Balanced Dataset**: SMOTE technique for handling imbalanced data
- **Interactive Dashboard**: Test with real fraud/normal samples
- **Model Comparison**: Performance metrics and visualizations
- **REST API**: Easy integration with other systems

## 📊 Model Performance

The system trains and compares three different models:
- **Logistic Regression** with balanced class weights
- **Random Forest** with optimized hyperparameters
- **XGBoost** with scale_pos_weight adjustment

Best model is automatically selected based on F1-score performance.

## 🛠️ Installation

### Prerequisites
- Python 3.8+
- pip package manager

### Setup

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd fraud-detection
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Download the dataset**
   - Download the Credit Card Fraud Detection dataset from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
   - Place `creditcard.csv` in the project root directory
   - **Note**: The dataset and trained model files are not included in this repository due to size constraints

## 🎯 Usage

### 1. Train the Model

First, train the fraud detection models:

```bash
python fraud_detection.py
```

This will:
- Load and preprocess the dataset
- Train multiple ML models
- Evaluate and compare performance
- Save the best model as `fraud_detection_model.pkl`
- Generate visualization results in `fraud_detection_results.png`

### 2. Run the Web Application

Start the Flask web server:

```bash
python app.py
```

Access the dashboard at: `http://localhost:5000`

## 🌐 Web Dashboard Features

### Transaction Analysis
- **Load Samples**: Test with real fraud/normal transactions
- **Real-time Prediction**: Instant fraud probability calculation
- **Visual Feedback**: Clear fraud/legitimate indicators

### Model Testing
- **Batch Testing**: Run 10 test predictions automatically
- **Accuracy Metrics**: View model performance in real-time
- **Sample Generation**: Generate random, fraud, or normal samples

### System Statistics
- Dataset overview with fraud rates
- Model information and status
- Performance metrics display

## 🔧 API Endpoints

### POST `/api/predict`
Predict if a transaction is fraudulent
```json
{
  "features": [array of 30 transaction features]
}
```

### GET `/api/model_info`
Get information about the loaded model

### GET `/api/stats`
Get dataset statistics

### GET `/api/generate_sample?type=fraud|normal|random`
Generate sample transactions for testing

### GET `/api/test_predictions`
Run batch predictions on known samples

## 📁 Project Structure

```
fraud-detection/
├── app.py                          # Flask web application
├── fraud_detection.py              # ML model training script
├── requirements.txt                # Python dependencies
├── creditcard.csv                  # Dataset (download from Kaggle)
├── fraud_detection_model.pkl       # Trained model (generated after training)
├── fraud_detection_results.png     # Performance visualizations (generated)
├── templates/
│   └── index.html                  # Web dashboard interface
├── .gitignore                      # Excludes large files (dataset, model)
└── README.md                       # This file
```

## 🧠 Machine Learning Pipeline

1. **Data Loading**: Load credit card transaction dataset
2. **Preprocessing**: Feature scaling with StandardScaler
3. **Balancing**: SMOTE oversampling for minority class
4. **Training**: Multiple algorithms with hyperparameter tuning
5. **Evaluation**: Comprehensive metrics (Precision, Recall, F1, ROC-AUC)
6. **Selection**: Best model based on F1-score
7. **Visualization**: Performance charts and confusion matrices

## 📈 Key Metrics

The system optimizes for:
- **Precision**: Minimize false fraud alerts
- **Recall**: Catch actual fraud cases
- **F1-Score**: Balance between precision and recall
- **ROC-AUC**: Overall model discrimination ability

## 🔒 Security Considerations

- Model files should be secured in production
- API endpoints should have authentication
- Input validation for all transaction data
- Rate limiting for prediction endpoints

## 🚀 Production Deployment

For production use:

1. **Use Gunicorn** (uncomment in requirements.txt)
   ```bash
   gunicorn -w 4 -b 0.0.0.0:5000 app:app
   ```

2. **Add Redis caching** (uncomment in requirements.txt)
3. **Implement authentication**
4. **Set up monitoring and logging**
5. **Use environment variables for configuration**

## 📊 Dataset Information

- **Source**: [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Size**: ~284,807 transactions
- **Features**: 30 (28 PCA-transformed + Time + Amount)
- **Target**: Binary classification (0=Normal, 1=Fraud)
- **Imbalance**: ~0.17% fraud cases
- **Note**: Dataset must be downloaded separately due to GitHub file size limits

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Dataset provided by Kaggle and the Machine Learning Group
- Built with scikit-learn, XGBoost, and Flask
- Visualization powered by matplotlib and seaborn

## 📞 Support

For issues and questions:
- Create an issue on GitHub
- Check the documentation
- Review the code comments for implementation details

