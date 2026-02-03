import os
import pandas as pd
import numpy as np
import json
from flask import render_template, request, redirect, url_for, flash, jsonify, send_file
from io import StringIO, BytesIO
import traceback

from app import app, db
from models import Dataset, ModelResult, Prediction
from ml_model import StudentDropoutModel, generate_feature_importance_chart, generate_roc_curve_chart
from utils import save_uploaded_file, load_dataset, get_column_info, prepare_data_for_visualization

# Initialize the model
dropout_model = StudentDropoutModel()

@app.route('/')
def index():
    """Home page route"""
    # Get latest datasets
    datasets = Dataset.query.order_by(Dataset.upload_date.desc()).limit(5).all()
    
    # Get latest models
    models = ModelResult.query.order_by(ModelResult.training_date.desc()).limit(5).all()
    
    # Get latest predictions
    predictions = Prediction.query.order_by(Prediction.prediction_date.desc()).limit(5).all()
    
    return render_template('index.html', 
                          datasets=datasets, 
                          models=models, 
                          predictions=predictions)

@app.route('/upload', methods=['GET', 'POST'])
def upload():
    """Data upload page"""
    if request.method == 'POST':
        # Check if a file was uploaded
        if 'file' not in request.files:
            flash('No file part', 'danger')
            return redirect(request.url)
        
        file = request.files['file']
        
        # If user did not select a file
        if file.filename == '':
            flash('No file selected', 'danger')
            return redirect(request.url)
        
        # Save the file and create dataset record
        dataset = save_uploaded_file(file)
        
        if dataset:
            flash(f'File {dataset.original_filename} uploaded successfully!', 'success')
            return redirect(url_for('dataset_detail', dataset_id=dataset.id))
        else:
            flash('Error uploading file', 'danger')
    
    # Get all datasets for the list view
    datasets = Dataset.query.order_by(Dataset.upload_date.desc()).all()
    
    return render_template('upload.html', datasets=datasets)

@app.route('/dataset/<int:dataset_id>')
def dataset_detail(dataset_id):
    """Dataset detail page"""
    dataset = Dataset.query.get_or_404(dataset_id)
    
    # Load the dataset
    df = load_dataset(dataset_id)
    
    if df is None:
        flash('Error loading dataset', 'danger')
        return redirect(url_for('upload'))
    
    # Get column information
    column_info = get_column_info(df)
    
    # Get data summary for visualizations
    data_summary = prepare_data_for_visualization(df)
    
    # Generate preview of the first 10 rows
    preview_html = df.head(10).to_html(classes='table table-striped table-hover', index=False)
    
    return render_template('upload.html', 
                          dataset=dataset, 
                          preview_html=preview_html,
                          column_info=column_info,
                          data_summary=json.dumps(data_summary))

@app.route('/model', methods=['GET', 'POST'])
def model():
    """Model training page"""
    if request.method == 'POST':
        # Get form data
        dataset_id = request.form.get('dataset_id')
        target_column = request.form.get('target_column')
        test_size = float(request.form.get('test_size', 0.25))
        
        if not dataset_id or not target_column:
            flash('Please select a dataset and target column', 'danger')
            return redirect(url_for('model'))
        
        try:
            # Load the dataset
            df = load_dataset(int(dataset_id))
            
            if df is None:
                flash('Error loading dataset', 'danger')
                return redirect(url_for('model'))
            
            # Train the model
            metrics = dropout_model.train(df, target_column, test_size=test_size)
            
            # Save the model
            model_id = dropout_model.save_model(int(dataset_id), metrics)
            
            flash('Model trained successfully!', 'success')
            return redirect(url_for('model_detail', model_id=model_id))
        
        except Exception as e:
            app.logger.error(f"Error training model: {str(e)}")
            app.logger.error(traceback.format_exc())
            flash(f'Error training model: {str(e)}', 'danger')
    
    # Get all datasets for the selection dropdown
    datasets = Dataset.query.order_by(Dataset.upload_date.desc()).all()
    
    # Get all models
    models = ModelResult.query.order_by(ModelResult.training_date.desc()).all()
    
    return render_template('model.html', datasets=datasets, models=models)

@app.route('/model/<int:model_id>')
def model_detail(model_id):
    """Model detail page"""
    model_result = ModelResult.query.get_or_404(model_id)
    
    # Load feature importance
    feature_importance = json.loads(model_result.feature_importance) if model_result.feature_importance else []
    
    # Generate feature importance chart
    feature_chart = generate_feature_importance_chart(feature_importance)
    
    return render_template('model.html', 
                          model=model_result,
                          feature_importance=feature_importance,
                          feature_chart=feature_chart)

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    """Prediction page"""
    if request.method == 'POST':
        model_id = request.form.get('model_id')
        student_identifier = request.form.get('student_identifier', '')
        
        if not model_id:
            flash('Please select a model', 'danger')
            return redirect(url_for('predict'))
        
        try:
            # Load the model
            model_id = int(model_id)
            dropout_model.load_model(model_id)
            
            # Get the model record
            model_result = ModelResult.query.get_or_404(model_id)
            
            # Get the dataset
            dataset = Dataset.query.get_or_404(model_result.dataset_id)
            
            # Load the dataset to get column names
            df = load_dataset(dataset.id)
            
            if df is None:
                flash('Error loading dataset', 'danger')
                return redirect(url_for('predict'))
            
            # Build input data from form
            input_data = {}
            for column in df.columns:
                if column in request.form:
                    # Try to convert to appropriate type
                    if column in dropout_model.numerical_features:
                        try:
                            input_data[column] = float(request.form[column])
                        except ValueError:
                            input_data[column] = request.form[column]
                    else:
                        input_data[column] = request.form[column]
            
            # Make prediction
            input_df = pd.DataFrame([input_data])
            dropout_probability, risk_level = dropout_model.predict(input_df)
            
            # Store prediction in database
            prediction = Prediction(
                model_id=model_id,
                student_identifier=student_identifier,
                input_data=json.dumps(input_data),
                prediction_result=float(dropout_probability[0]),
                dropout_risk=risk_level[0]
            )
            
            db.session.add(prediction)
            db.session.commit()
            
            flash('Prediction made successfully!', 'success')
            return redirect(url_for('prediction_detail', prediction_id=prediction.id))
        
        except Exception as e:
            app.logger.error(f"Error making prediction: {str(e)}")
            app.logger.error(traceback.format_exc())
            flash(f'Error making prediction: {str(e)}', 'danger')
    
    # Get all models for the selection dropdown
    models = ModelResult.query.order_by(ModelResult.training_date.desc()).all()
    
    # Recent predictions
    predictions = Prediction.query.order_by(Prediction.prediction_date.desc()).limit(10).all()
    
    return render_template('predict.html', models=models, predictions=predictions)

@app.route('/prediction/<int:prediction_id>')
def prediction_detail(prediction_id):
    """Prediction detail page"""
    prediction = Prediction.query.get_or_404(prediction_id)
    
    # Parse input data
    input_data = json.loads(prediction.input_data)
    
    return render_template('results.html', prediction=prediction, input_data=input_data)

@app.route('/get_dataset_columns', methods=['GET'])
def get_dataset_columns():
    """API endpoint to get columns of a dataset"""
    dataset_id = request.args.get('dataset_id')
    
    if not dataset_id:
        return jsonify({'error': 'No dataset ID provided'}), 400
    
    try:
        # Load the dataset
        df = load_dataset(int(dataset_id))
        
        if df is None:
            return jsonify({'error': 'Error loading dataset'}), 400
        
        # Get column information
        column_info = get_column_info(df)
        
        return jsonify(column_info)
    
    except Exception as e:
        app.logger.error(f"Error getting dataset columns: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/get_model_form', methods=['GET'])
def get_model_form():
    """API endpoint to get prediction form for a model"""
    model_id = request.args.get('model_id')
    
    if not model_id:
        return jsonify({'error': 'No model ID provided'}), 400
    
    try:
        # Load the model
        model_id = int(model_id)
        dropout_model.load_model(model_id)
        
        # Get the model record
        model_result = ModelResult.query.get_or_404(model_id)
        
        # Get the dataset
        dataset = Dataset.query.get_or_404(model_result.dataset_id)
        
        # Load the dataset to get column names
        df = load_dataset(dataset.id)
        
        if df is None:
            return jsonify({'error': 'Error loading dataset'}), 400
        
        # Get column information, excluding any target columns
        # We're trying to find potential target columns by common names
        potential_target_columns = ['dropout', 'dropped_out', 'drop_out', 'target']
        
        form_fields = []
        for column in df.columns:
            # Skip likely target columns
            if column.lower() in potential_target_columns:
                continue
            
            field_type = 'text'
            options = []
            
            # Determine field type and options
            if column in dropout_model.categorical_features:
                field_type = 'select'
                # Get unique values for the column
                unique_values = df[column].dropna().unique().tolist()
                # Convert numpy types to native Python types
                serializable_values = []
                for val in unique_values:
                    if isinstance(val, (np.int64, np.int32)):
                        serializable_values.append(int(val))
                    elif isinstance(val, (np.float64, np.float32)):
                        serializable_values.append(float(val))
                    else:
                        serializable_values.append(val)
                
                options = [{'value': str(val), 'label': str(val)} for val in serializable_values]
            elif column in dropout_model.numerical_features:
                field_type = 'number'
                # Get min and max for range
                if pd.isna(df[column].min()):
                    min_val = None
                else:
                    min_val_raw = df[column].min()
                    min_val = float(min_val_raw) if isinstance(min_val_raw, (np.float64, np.float32)) else int(min_val_raw) if isinstance(min_val_raw, (np.int64, np.int32)) else min_val_raw
                
                if pd.isna(df[column].max()):
                    max_val = None
                else:
                    max_val_raw = df[column].max()
                    max_val = float(max_val_raw) if isinstance(max_val_raw, (np.float64, np.float32)) else int(max_val_raw) if isinstance(max_val_raw, (np.int64, np.int32)) else max_val_raw
                
                step = 0.1 if 'float' in str(df[column].dtype) else 1
                
                options = {
                    'min': min_val,
                    'max': max_val,
                    'step': step
                }
            
            form_fields.append({
                'name': column,
                'label': column.replace('_', ' ').title(),
                'type': field_type,
                'options': options,
                'required': False
            })
        
        return jsonify({'form_fields': form_fields})
    
    except Exception as e:
        app.logger.error(f"Error getting model form: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api')
def api_docs():
    """API documentation page"""
    return render_template('api.html')

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for making predictions"""
    data = request.json
    
    if not data:
        return jsonify({'error': 'No data provided'}), 400
    
    model_id = data.get('model_id')
    student_data = data.get('student_data')
    
    if not model_id or not student_data:
        return jsonify({'error': 'Missing model_id or student_data'}), 400
    
    try:
        # Load the model
        model_id = int(model_id)
        dropout_model.load_model(model_id)
        
        # Make prediction
        input_df = pd.DataFrame([student_data])
        dropout_probability, risk_level = dropout_model.predict(input_df)
        
        # Store prediction in database
        prediction = Prediction(
            model_id=model_id,
            student_identifier=student_data.get('student_id', ''),
            input_data=json.dumps(student_data),
            prediction_result=float(dropout_probability[0]),
            dropout_risk=risk_level[0]
        )
        
        db.session.add(prediction)
        db.session.commit()
        
        return jsonify({
            'prediction_id': prediction.id,
            'dropout_probability': float(dropout_probability[0]),
            'risk_level': risk_level[0]
        })
    
    except Exception as e:
        app.logger.error(f"API prediction error: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/models', methods=['GET'])
def api_models():
    """API endpoint to list available models"""
    models = ModelResult.query.order_by(ModelResult.training_date.desc()).all()
    
    models_data = []
    for model in models:
        dataset = Dataset.query.get(model.dataset_id)
        models_data.append({
            'id': model.id,
            'dataset_id': model.dataset_id,
            'dataset_name': dataset.original_filename if dataset else 'Unknown',
            'accuracy': model.accuracy,
            'f1_score': model.f1_score,
            'training_date': model.training_date.isoformat()
        })
    
    return jsonify({'models': models_data})

@app.route('/api/datasets', methods=['GET'])
def api_datasets():
    """API endpoint to list available datasets"""
    datasets = Dataset.query.order_by(Dataset.upload_date.desc()).all()
    
    datasets_data = []
    for dataset in datasets:
        datasets_data.append({
            'id': dataset.id,
            'name': dataset.original_filename,
            'rows': dataset.rows,
            'columns': dataset.columns,
            'upload_date': dataset.upload_date.isoformat()
        })
    
    return jsonify({'datasets': datasets_data})
