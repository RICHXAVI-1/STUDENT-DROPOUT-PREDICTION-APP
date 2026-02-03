from app import db
from datetime import datetime
import numpy as np

class Dataset(db.Model):
    """Model to store uploaded datasets information"""
    id = db.Column(db.Integer, primary_key=True)
    filename = db.Column(db.String(255), nullable=False)
    original_filename = db.Column(db.String(255), nullable=False)
    rows = db.Column(db.Integer, nullable=True)
    columns = db.Column(db.Integer, nullable=True)
    upload_date = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Store metadata about the dataset
    has_demographics = db.Column(db.Boolean, default=False)
    has_academic = db.Column(db.Boolean, default=False)
    has_socioeconomic = db.Column(db.Boolean, default=False)
    has_behavioral = db.Column(db.Boolean, default=False)
    
    def __repr__(self):
        return f'<Dataset {self.original_filename}>'

class ModelResult(db.Model):
    """Model to store trained model results"""
    id = db.Column(db.Integer, primary_key=True)
    dataset_id = db.Column(db.Integer, db.ForeignKey('dataset.id'), nullable=False)
    accuracy = db.Column(db.Float, nullable=False)
    precision = db.Column(db.Float, nullable=True)
    recall = db.Column(db.Float, nullable=True)
    f1_score = db.Column(db.Float, nullable=True)
    roc_auc = db.Column(db.Float, nullable=True)
    feature_importance = db.Column(db.Text, nullable=True)  # JSON string of feature importance
    training_date = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Add relationship to dataset
    dataset = db.relationship('Dataset', backref=db.backref('model_results', lazy=True))
    
    def __repr__(self):
        return f'<ModelResult id={self.id} accuracy={self.accuracy:.2f}>'

class Prediction(db.Model):
    """Model to store individual predictions"""
    id = db.Column(db.Integer, primary_key=True)
    model_id = db.Column(db.Integer, db.ForeignKey('model_result.id'), nullable=False)
    student_identifier = db.Column(db.String(100), nullable=True)  # Optional identifier, like student ID
    input_data = db.Column(db.Text, nullable=False)  # JSON string of input features
    prediction_result = db.Column(db.Float, nullable=False)  # Probability of dropout
    dropout_risk = db.Column(db.String(20), nullable=False)  # 'Low', 'Medium', 'High' based on thresholds
    prediction_date = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Add relationship to model
    model = db.relationship('ModelResult', backref=db.backref('predictions', lazy=True))
    
    def __repr__(self):
        return f'<Prediction id={self.id} risk={self.dropout_risk}>'
    
    @property
    def risk_color(self):
        """Return Bootstrap color class based on risk level"""
        if self.dropout_risk == 'Low':
            return 'success'
        elif self.dropout_risk == 'Medium':
            return 'warning'
        else:  # High
            return 'danger'
