import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
import xgboost as xgb
from imblearn.over_sampling import SMOTE
import pickle
import warnings
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
warnings.filterwarnings('ignore')

class FraudDetectionSystem:
    def __init__(self):
        self.scaler = StandardScaler()
        self.models = {}
        self.best_model = None
        self.best_model_name = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.feature_names = None
        self.df = None
        
    def load_data(self, filepath='creditcard.csv'):
        """Load the fraud detection dataset"""
        print("Loading dataset...")
        try:
            self.df = pd.read_csv(filepath)
            print(f"Dataset loaded successfully!")
            print(f"Shape: {self.df.shape}")
            print(f"\nClass distribution:")
            print(self.df['Class'].value_counts())
            print(f"\nFraud percentage: {(self.df['Class'].sum() / len(self.df)) * 100:.4f}%")
            return True
        except FileNotFoundError:
            print(f"Error: {filepath} not found!")
            print("\nPlease download the dataset from:")
            print("https://www.kaggle.com/mlg-ulb/creditcardfraud")
            return False
    
    def preprocess_data(self):
        """Preprocess the data"""
        print("\nPreprocessing data...")
        
        # Separate features and target
        X = self.df.drop('Class', axis=1)
        y = self.df['Class']
        
        self.feature_names = X.columns.tolist()
        
        # Split the data - stratified to maintain class distribution
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        
        print(f"Training set: {self.X_train.shape}")
        print(f"Test set: {self.X_test.shape}")
        print(f"Training fraud cases: {self.y_train.sum()}")
        print(f"Test fraud cases: {self.y_test.sum()}")
        
        # Scale features BEFORE SMOTE
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        # Apply SMOTE with more conservative ratio
        print("\nApplying SMOTE to balance the dataset...")
        smote = SMOTE(random_state=42, sampling_strategy=0.8, k_neighbors=5)
        self.X_train_balanced, self.y_train_balanced = smote.fit_resample(
            self.X_train_scaled, self.y_train
        )
        
        print(f"Balanced training set: {self.X_train_balanced.shape}")
        print(f"Fraud cases after SMOTE: {self.y_train_balanced.sum()}")
        print(f"Normal cases after SMOTE: {len(self.y_train_balanced) - self.y_train_balanced.sum()}")
        
    def train_models(self):
        """Train multiple models with better hyperparameters"""
        print("\n" + "="*60)
        print("TRAINING MODELS")
        print("="*60)
        
        # 1. Logistic Regression
        print("\n1. Training Logistic Regression...")
        lr_model = LogisticRegression(
            random_state=42, 
            max_iter=1000, 
            class_weight='balanced',
            C=0.01
        )
        lr_model.fit(self.X_train_balanced, self.y_train_balanced)
        self.models['Logistic Regression'] = lr_model
        
        # 2. Random Forest with better parameters
        print("2. Training Random Forest...")
        rf_model = RandomForestClassifier(
            n_estimators=100, 
            random_state=42,
            max_depth=8,
            min_samples_split=10,
            min_samples_leaf=4,
            class_weight='balanced',
            n_jobs=-1
        )
        rf_model.fit(self.X_train_balanced, self.y_train_balanced)
        self.models['Random Forest'] = rf_model
        
        # 3. XGBoost with adjusted parameters
        print("3. Training XGBoost...")
        scale_pos_weight = (len(self.y_train_balanced) - self.y_train_balanced.sum()) / self.y_train_balanced.sum()
        xgb_model = xgb.XGBClassifier(
            n_estimators=100,
            random_state=42,
            scale_pos_weight=scale_pos_weight,
            learning_rate=0.05,
            max_depth=4,
            min_child_weight=5,
            subsample=0.8,
            colsample_bytree=0.8,
            use_label_encoder=False,
            eval_metric='logloss'
        )
        xgb_model.fit(self.X_train_balanced, self.y_train_balanced)
        self.models['XGBoost'] = xgb_model
        
        print("\nAll models trained successfully!")
    
    def evaluate_models(self):
        """Evaluate all trained models"""
        print("\n" + "="*60)
        print("MODEL EVALUATION ON TEST SET")
        print("="*60)
        
        results = {}
        best_f1 = 0
        
        for name, model in self.models.items():
            print(f"\n{name}:")
            print("-" * 50)
            
            y_pred = model.predict(self.X_test_scaled)
            
            # Calculate metrics
            accuracy = accuracy_score(self.y_test, y_pred)
            precision = precision_score(self.y_test, y_pred)
            recall = recall_score(self.y_test, y_pred)
            f1 = f1_score(self.y_test, y_pred)
            
            print(f"Accuracy:  {accuracy:.4f}")
            print(f"Precision: {precision:.4f}")
            print(f"Recall:    {recall:.4f}")
            print(f"F1-Score:  {f1:.4f}")
            
            # ROC-AUC
            y_proba = model.predict_proba(self.X_test_scaled)[:, 1]
            roc_auc = roc_auc_score(self.y_test, y_proba)
            print(f"ROC-AUC:   {roc_auc:.4f}")
            
            # Confusion Matrix
            cm = confusion_matrix(self.y_test, y_pred)
            print(f"\nConfusion Matrix:")
            print(f"TN: {cm[0][0]:5d} | FP: {cm[0][1]:5d}")
            print(f"FN: {cm[1][0]:5d} | TP: {cm[1][1]:5d}")
            
            # Calculate detection rates
            fraud_caught = cm[1][1]
            fraud_total = cm[1][0] + cm[1][1]
            false_alarms = cm[0][1]
            
            print(f"\nFraud Detection: {fraud_caught}/{fraud_total} ({(fraud_caught/fraud_total)*100:.1f}%)")
            print(f"False Alarms: {false_alarms}")
            
            results[name] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'roc_auc': roc_auc,
                'confusion_matrix': cm,
                'predictions': y_pred,
                'probabilities': y_proba
            }
            
            # Track best model based on F1 score
            if f1 > best_f1:
                best_f1 = f1
                self.best_model = model
                self.best_model_name = name
        
        print(f"\n{'='*60}")
        print(f"BEST MODEL: {self.best_model_name} (F1-Score: {best_f1:.4f})")
        print(f"{'='*60}")
        
        return results
    
    def visualize_results(self, results):
        """Create visualizations"""
        print("\nGenerating visualizations...")
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Fraud Detection Model Performance', fontsize=16, fontweight='bold')
        
        # 1. Model Comparison
        metrics_df = pd.DataFrame({
            name: {
                'Accuracy': res['accuracy'],
                'Precision': res['precision'],
                'Recall': res['recall'],
                'F1-Score': res['f1']
            }
            for name, res in results.items()
        }).T
        
        metrics_df.plot(kind='bar', ax=axes[0, 0])
        axes[0, 0].set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
        axes[0, 0].set_ylabel('Score')
        axes[0, 0].set_xlabel('Model')
        axes[0, 0].legend(loc='lower right')
        axes[0, 0].set_ylim([0, 1])
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # 2. Confusion Matrix for best model
        cm = results[self.best_model_name]['confusion_matrix']
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 1])
        axes[0, 1].set_title(f'Confusion Matrix - {self.best_model_name}', fontsize=14, fontweight='bold')
        axes[0, 1].set_ylabel('Actual')
        axes[0, 1].set_xlabel('Predicted')
        
        # 3. ROC Curves for all models
        for name, res in results.items():
            y_proba = res['probabilities']
            fpr, tpr, _ = roc_curve(self.y_test, y_proba)
            roc_auc = res['roc_auc']
            axes[1, 0].plot(fpr, tpr, label=f'{name} (AUC = {roc_auc:.4f})', linewidth=2)
        
        axes[1, 0].plot([0, 1], [0, 1], 'k--', label='Random Classifier')
        axes[1, 0].set_title('ROC Curves Comparison', fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('False Positive Rate')
        axes[1, 0].set_ylabel('True Positive Rate')
        axes[1, 0].legend(loc='lower right')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Feature Importance
        if self.best_model_name in ['Random Forest', 'XGBoost']:
            importances = self.best_model.feature_importances_
            indices = np.argsort(importances)[-15:]  # Top 15 features
            
            axes[1, 1].barh(range(len(indices)), importances[indices], color='steelblue')
            axes[1, 1].set_yticks(range(len(indices)))
            axes[1, 1].set_yticklabels([self.feature_names[i] for i in indices])
            axes[1, 1].set_title(f'Top 15 Feature Importance - {self.best_model_name}', 
                                fontsize=14, fontweight='bold')
            axes[1, 1].set_xlabel('Importance')
            axes[1, 1].grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        plt.savefig('fraud_detection_results.png', dpi=300, bbox_inches='tight')
        print("Results saved to 'fraud_detection_results.png'")
        
    def save_model(self, filename='fraud_detection_model.pkl'):
        """Save the trained model"""
        model_data = {
            'best_model': self.best_model,
            'best_model_name': self.best_model_name,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'all_models': self.models,
            'df': self.df  # Save dataset for generating samples
        }
        
        with open(filename, 'wb') as f:
            pickle.dump(model_data, f)
        print(f"\nModel saved to {filename}")
    
    def load_model(self, filename='fraud_detection_model.pkl'):
        """Load a trained model"""
        try:
            with open(filename, 'rb') as f:
                model_data = pickle.load(f)
            
            self.best_model = model_data['best_model']
            self.best_model_name = model_data['best_model_name']
            self.scaler = model_data['scaler']
            self.feature_names = model_data['feature_names']
            self.models = model_data.get('all_models', {})
            self.df = model_data.get('df', None)
            
            print(f"Model loaded from {filename}")
            print(f"Best model: {self.best_model_name}")
            return True
        except FileNotFoundError:
            print(f"Model file {filename} not found")
            return False
    
    def predict_transaction(self, transaction_data):
        """Predict if a transaction is fraudulent"""
        if self.best_model is None:
            raise ValueError("No model loaded. Please train or load a model first.")
        
        # Scale the data
        transaction_scaled = self.scaler.transform(transaction_data)
        
        # Make prediction
        prediction = self.best_model.predict(transaction_scaled)
        probability = self.best_model.predict_proba(transaction_scaled)[:, 1]
        
        return prediction, probability

def main():
    """Main training function"""
    print("="*60)
    print("FRAUDULENT TRANSACTION DETECTION SYSTEM V2")
    print("="*60)
    
    # Initialize system
    fraud_detector = FraudDetectionSystem()
    
    # Load data
    if not fraud_detector.load_data():
        print("\nPlease download the Credit Card Fraud Detection dataset from Kaggle")
        print("https://www.kaggle.com/mlg-ulb/creditcardfraud")
        return
    
    # Preprocess
    fraud_detector.preprocess_data()
    
    # Train models
    fraud_detector.train_models()
    
    # Evaluate
    results = fraud_detector.evaluate_models()
    
    # Visualize
    fraud_detector.visualize_results(results)
    
    # Save model
    fraud_detector.save_model()
    
    # Test with sample predictions
    print("\n" + "="*60)
    print("TESTING WITH SAMPLE PREDICTIONS")
    print("="*60)
    
    # Test with known fraud
    fraud_samples = fraud_detector.df[fraud_detector.df['Class'] == 1].sample(3)
    print("\nTesting with 3 KNOWN FRAUD transactions:")
    for idx, (_, row) in enumerate(fraud_samples.iterrows(), 1):
        features = row.drop('Class').values.reshape(1, -1)
        pred, prob = fraud_detector.predict_transaction(features)
        print(f"{idx}. Prediction: {'FRAUD' if pred[0] == 1 else 'NORMAL'} "
              f"(Probability: {prob[0]*100:.2f}%) - Actual: FRAUD")
    
    # Test with known normal
    normal_samples = fraud_detector.df[fraud_detector.df['Class'] == 0].sample(3)
    print("\nTesting with 3 KNOWN NORMAL transactions:")
    for idx, (_, row) in enumerate(normal_samples.iterrows(), 1):
        features = row.drop('Class').values.reshape(1, -1)
        pred, prob = fraud_detector.predict_transaction(features)
        print(f"{idx}. Prediction: {'FRAUD' if pred[0] == 1 else 'NORMAL'} "
              f"(Probability: {prob[0]*100:.2f}%) - Actual: NORMAL")
    
    print("\n" + "="*60)
    print("Training completed successfully!")
    print("="*60)
    print("\nNext steps:")
    print("1. Check 'fraud_detection_results.png' for visualizations")
    print("2. Run 'python app_v2.py' to start the web application")

if __name__ == "__main__":
    main()