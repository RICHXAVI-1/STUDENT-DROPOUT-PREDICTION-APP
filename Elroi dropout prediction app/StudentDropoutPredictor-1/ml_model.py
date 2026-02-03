import pandas as pd
import numpy as np
import json
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import io
import base64
from sklearn.model_selection import cross_val_score

from app import app
from models import Dataset, ModelResult, db

class StudentDropoutModel:
    """Class to handle the machine learning model for student dropout prediction"""
    
    def __init__(self):
        self.model = None
        self.preprocessor = None
        self.features = None
        self.target = None
        self.categorical_features = None
        self.numerical_features = None
        self.feature_names = None
        self.model_path = "trained_model"
        
        # Create the model_path directory if it doesn't exist
        os.makedirs(self.model_path, exist_ok=True)
    
    def preprocess_data(self, df, target_column=None, categorical_columns=None, numerical_columns=None):
        """
        Preprocess the dataframe for training or prediction
        
        Args:
            df: pandas DataFrame with student data
            target_column: column name of the dropout label (1 for dropout, 0 for not)
            categorical_columns: list of categorical column names
            numerical_columns: list of numerical column names
            
        Returns:
            X: preprocessed features
            y: target values (if target_column is provided)
            preprocessor: fitted column transformer
        """
        # Auto-identify column types if not provided
        if categorical_columns is None:
            categorical_columns = df.select_dtypes(include=['object', 'category']).columns.tolist()
            # Skip the target column if it's categorical
            if target_column in categorical_columns:
                categorical_columns.remove(target_column)
        
        if numerical_columns is None:
            numerical_columns = df.select_dtypes(include=['number']).columns.tolist()
            # Skip the target column if it's numerical
            if target_column in numerical_columns:
                numerical_columns.remove(target_column)
        
        # Store for later use
        self.categorical_features = categorical_columns
        self.numerical_features = numerical_columns
        
        # Create preprocessing pipeline for numerical features
        numerical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        # Create preprocessing pipeline for categorical features
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OneHotEncoder(handle_unknown='ignore'))
        ])
        
        # Combine preprocessing steps
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numerical_transformer, numerical_columns),
                ('cat', categorical_transformer, categorical_columns)
            ])
        
        # Store the preprocessor
        self.preprocessor = preprocessor
        
        # Prepare the target if provided
        if target_column:
            # Store feature names for later
            self.features = df.drop(columns=[target_column])
            self.target = df[target_column]
            self.feature_names = list(self.features.columns)
            
            # Preprocess the features
            X = preprocessor.fit_transform(self.features)
            y = self.target
            
            return X, y, preprocessor
        else:
            # For prediction only, no target column
            X = preprocessor.transform(df)
            return X
    
    def train(self, df, target_column, test_size=0.25, random_state=42):
        """
        Train the logistic regression model
        
        Args:
            df: pandas DataFrame with student data
            target_column: column name for the dropout label
            test_size: proportion of data to use for testing
            random_state: random seed for reproducibility
            
        Returns:
            Dictionary with model metrics
        """
        # Preprocess data
        X, y, _ = self.preprocess_data(df, target_column)
        
        # Split into train and test sets
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Train the model
        self.model = LogisticRegression(max_iter=1000, random_state=random_state)
        self.model.fit(X_train, y_train)
        
        # Make predictions on test set
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1': f1_score(y_test, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_test, y_pred_proba),
            'confusion_matrix': {
                'true_negatives': ((y_test == 0) & (y_pred == 0)).sum(),
                'false_positives': ((y_test == 0) & (y_pred == 1)).sum(),
                'false_negatives': ((y_test == 1) & (y_pred == 0)).sum(),
                'true_positives': ((y_test == 1) & (y_pred == 1)).sum()
            }
        }
        
        # Get feature importance
        if hasattr(self.model, 'coef_'):
            # Get feature names after one-hot encoding
            feature_names = []
            for name, transformer, columns in self.preprocessor.transformers_:
                if name == 'cat':
                    # For categorical columns, get the encoder
                    encoder = transformer.named_steps['encoder']
                    # Get all the categories
                    categories = encoder.categories_
                    # For each column and its categories
                    for i, column in enumerate(columns):
                        for category in categories[i]:
                            feature_names.append(f"{column}_{category}")
                else:
                    # For numerical columns, just use the column names
                    feature_names.extend(columns)
            
            # Get coefficients and feature names
            coefficients = self.model.coef_[0]
            
            # Sort by absolute importance
            importance = sorted(zip(feature_names, coefficients), key=lambda x: abs(x[1]), reverse=True)
            
            # Store top 15 feature importance
            metrics['feature_importance'] = [
                {"feature": feature, "importance": float(imp)}
                for feature, imp in importance[:15]
            ]
        
        # Generate ROC curve
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        metrics['roc_curve'] = {'fpr': fpr.tolist(), 'tpr': tpr.tolist()}
        
        # Perform cross-validation
        cv_scores = cross_val_score(
            LogisticRegression(max_iter=1000, random_state=random_state),
            X, y, cv=5, scoring='accuracy'
        )
        
        metrics['cross_validation'] = {
            'scores': cv_scores.tolist(),
            'mean': cv_scores.mean(),
            'std': cv_scores.std()
        }
        
        return metrics
    
    def predict(self, data):
        """
        Make predictions with the trained model
        
        Args:
            data: DataFrame or dict containing student data
            
        Returns:
            predicted probability of dropout
        """
        if self.model is None:
            raise ValueError("Model is not trained yet")
        
        # Convert dict to DataFrame if needed
        if isinstance(data, dict):
            data = pd.DataFrame([data])
        
        # Preprocess the input data
        X = self.preprocessor.transform(data)
        
        # Make prediction
        dropout_prob = self.model.predict_proba(X)[:, 1]
        
        # Categorize the risk level
        risk_levels = []
        for prob in dropout_prob:
            if prob < 0.3:
                risk_levels.append('Low')
            elif prob < 0.7:
                risk_levels.append('Medium')
            else:
                risk_levels.append('High')
        
        return dropout_prob, risk_levels

    def save_model(self, dataset_id, metrics):
        """
        Save the model and preprocessor to disk and store results in database
        
        Args:
            dataset_id: ID of the dataset used for training
            metrics: Dictionary of model metrics
            
        Returns:
            ID of the saved model result
        """
        # Save the model and preprocessor to disk
        model_filename = f"{self.model_path}/model_{dataset_id}.pkl"
        preprocessor_filename = f"{self.model_path}/preprocessor_{dataset_id}.pkl"
        
        with open(model_filename, 'wb') as f:
            pickle.dump(self.model, f)
        
        with open(preprocessor_filename, 'wb') as f:
            pickle.dump(self.preprocessor, f)
        
        # Save feature names
        feature_names_file = f"{self.model_path}/feature_names_{dataset_id}.json"
        with open(feature_names_file, 'w') as f:
            json.dump({
                'feature_names': self.feature_names,
                'categorical_features': self.categorical_features,
                'numerical_features': self.numerical_features
            }, f)
        
        # Store model results in database
        feature_importance_json = json.dumps(metrics.get('feature_importance', []))
        
        model_result = ModelResult(
            dataset_id=dataset_id,
            accuracy=metrics['accuracy'],
            precision=metrics['precision'],
            recall=metrics['recall'],
            f1_score=metrics['f1'],
            roc_auc=metrics['roc_auc'],
            feature_importance=feature_importance_json
        )
        
        db.session.add(model_result)
        db.session.commit()
        
        return model_result.id
    
    def load_model(self, model_id):
        """
        Load a saved model by ID
        
        Args:
            model_id: ID of the model result in database
            
        Returns:
            True if successful
        """
        # Get the model result from database
        model_result = ModelResult.query.get(model_id)
        if not model_result:
            raise ValueError(f"Model with ID {model_id} not found")
        
        dataset_id = model_result.dataset_id
        
        # Load the model and preprocessor from disk
        model_filename = f"{self.model_path}/model_{dataset_id}.pkl"
        preprocessor_filename = f"{self.model_path}/preprocessor_{dataset_id}.pkl"
        feature_names_file = f"{self.model_path}/feature_names_{dataset_id}.json"
        
        try:
            with open(model_filename, 'rb') as f:
                self.model = pickle.load(f)
            
            with open(preprocessor_filename, 'rb') as f:
                self.preprocessor = pickle.load(f)
            
            with open(feature_names_file, 'r') as f:
                feature_data = json.load(f)
                self.feature_names = feature_data['feature_names']
                self.categorical_features = feature_data['categorical_features']
                self.numerical_features = feature_data['numerical_features']
            
            return True
        except (FileNotFoundError, IOError) as e:
            app.logger.error(f"Error loading model: {str(e)}")
            raise ValueError(f"Model files for model ID {model_id} not found")

def generate_feature_importance_chart(feature_importance):
    """Generate a bar chart of feature importance"""
    if not feature_importance:
        return None
    
    try:
        # Sort by importance
        features = [item['feature'] for item in feature_importance]
        importance = [item['importance'] for item in feature_importance]
        
        # Limit to top 10 features for clarity
        if len(features) > 10:
            features = features[:10]
            importance = importance[:10]
        
        # Create figure
        plt.figure(figsize=(10, 6))
        plt.barh(features, importance)
        plt.xlabel('Coefficient Value')
        plt.ylabel('Feature')
        plt.title('Feature Importance in Dropout Prediction')
        plt.tight_layout()
        
        # Save to a BytesIO object
        buf = io.BytesIO()
        plt.savefig(buf, format='svg')
        plt.close()
        
        # Encode the image to base64
        buf.seek(0)
        return buf.getvalue().decode('utf-8')
    except Exception as e:
        app.logger.error(f"Error generating feature importance chart: {str(e)}")
        return None

def generate_roc_curve_chart(fpr, tpr):
    """Generate a ROC curve chart"""
    try:
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, label='ROC Curve')
        plt.plot([0, 1], [0, 1], 'k--')  # Diagonal line
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve')
        plt.legend()
        plt.grid(True)
        
        # Save to a BytesIO object
        buf = io.BytesIO()
        plt.savefig(buf, format='svg')
        plt.close()
        
        # Encode the image
        buf.seek(0)
        return buf.getvalue().decode('utf-8')
    except Exception as e:
        app.logger.error(f"Error generating ROC curve chart: {str(e)}")
        return None
