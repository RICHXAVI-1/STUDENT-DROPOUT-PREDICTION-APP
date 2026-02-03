import os
import pandas as pd
import numpy as np
import uuid
import json
from werkzeug.utils import secure_filename
from flask import flash

from app import app
from models import Dataset, db

def allowed_file(filename):
    """Check if the uploaded file has an allowed extension"""
    ALLOWED_EXTENSIONS = {'csv', 'xlsx', 'xls'}
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def save_uploaded_file(file):
    """
    Save an uploaded file and create a Dataset record
    
    Args:
        file: FileStorage object from request.files
        
    Returns:
        Dataset object if successful, None otherwise
    """
    if file and allowed_file(file.filename):
        # Secure the filename and generate a unique filename
        original_filename = secure_filename(file.filename)
        file_ext = original_filename.rsplit('.', 1)[1].lower()
        unique_filename = f"{str(uuid.uuid4())}.{file_ext}"
        
        # Save the file
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        file.save(file_path)
        
        try:
            # Read the file to get metadata
            if file_ext in ['xlsx', 'xls']:
                df = pd.read_excel(file_path)
            else:  # csv
                df = pd.read_csv(file_path)
            
            # Extract column types to determine what kind of data we have
            categorical_columns = df.select_dtypes(include=['object', 'category']).columns.tolist()
            numerical_columns = df.select_dtypes(include=['number']).columns.tolist()
            
            # Check for different types of data based on column names
            # These are just heuristics and could be improved with more sophisticated detection
            has_demographics = any(col.lower() in ['age', 'gender', 'ethnicity', 'residence'] 
                                  for col in df.columns)
            
            has_academic = any(col.lower() in ['grade', 'gpa', 'attendance', 'course'] 
                              for col in df.columns)
            
            has_socioeconomic = any(col.lower() in ['income', 'family', 'parent', 'education', 'socioeconomic'] 
                                   for col in df.columns)
            
            has_behavioral = any(col.lower() in ['disciplinary', 'discipline', 'behavior', 'extracurricular', 'activity'] 
                                for col in df.columns)
            
            # Create dataset record
            dataset = Dataset(
                filename=unique_filename,
                original_filename=original_filename,
                rows=len(df),
                columns=len(df.columns),
                has_demographics=has_demographics,
                has_academic=has_academic,
                has_socioeconomic=has_socioeconomic,
                has_behavioral=has_behavioral
            )
            
            db.session.add(dataset)
            db.session.commit()
            
            return dataset
        
        except Exception as e:
            # If there was an error, delete the file and flash error
            if os.path.exists(file_path):
                os.remove(file_path)
            app.logger.error(f"Error processing uploaded file: {str(e)}")
            flash(f"Error processing file: {str(e)}", "danger")
            return None
    
    return None

def load_dataset(dataset_id):
    """
    Load a dataset from disk based on the dataset_id
    
    Args:
        dataset_id: ID of the dataset in the database
        
    Returns:
        pandas DataFrame if successful, None otherwise
    """
    try:
        # Get the dataset record
        dataset = Dataset.query.get(dataset_id)
        if not dataset:
            return None
        
        # Get the file path
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], dataset.filename)
        
        # Check if the file exists
        if not os.path.exists(file_path):
            return None
        
        # Load the file based on extension
        file_ext = dataset.filename.rsplit('.', 1)[1].lower()
        if file_ext in ['xlsx', 'xls']:
            df = pd.read_excel(file_path)
        else:  # csv
            df = pd.read_csv(file_path)
        
        return df
    
    except Exception as e:
        app.logger.error(f"Error loading dataset: {str(e)}")
        return None

def get_column_info(df):
    """
    Get information about DataFrame columns
    
    Args:
        df: pandas DataFrame
        
    Returns:
        Dictionary with column info
    """
    column_info = {
        'columns': [],
        'categorical_columns': [],
        'numerical_columns': []
    }
    
    # Get column names and types
    for col in df.columns:
        dtype = str(df[col].dtype)
        
        # Determine column type
        if df[col].dtype.name in ['object', 'category']:
            col_type = 'categorical'
            column_info['categorical_columns'].append(col)
            # Get unique values for categorical columns
            unique_values = int(df[col].nunique())  # Convert to Python int
            # Limit to 10 example values for display
            example_values = df[col].value_counts().head(10).index.tolist()
        else:
            col_type = 'numerical'
            column_info['numerical_columns'].append(col)
            # Get range for numerical columns
            unique_values = int(df[col].nunique())  # Convert to Python int
            
            # Convert min and max values to native Python types for JSON serialization
            if pd.isna(df[col].min()):
                min_val = 'N/A'
            else:
                min_val = float(df[col].min()) if 'float' in dtype else int(df[col].min())
                
            if pd.isna(df[col].max()):
                max_val = 'N/A'
            else:
                max_val = float(df[col].max()) if 'float' in dtype else int(df[col].max())
                
            example_values = f"Range: {min_val} to {max_val}"
        
        # Get missing value count and convert to native Python types
        missing_count = int(df[col].isna().sum())
        missing_percent = float((missing_count / len(df)) * 100)
        
        column_info['columns'].append({
            'name': col,
            'type': col_type,
            'dtype': dtype,
            'unique_values': unique_values,
            'missing_count': missing_count,
            'missing_percent': missing_percent,
            'example_values': example_values
        })
    
    return column_info

def prepare_data_for_visualization(df):
    """
    Prepare data summary for visualization
    
    Args:
        df: pandas DataFrame
        
    Returns:
        Dictionary with data summary for charts
    """
    data_summary = {}
    
    # Check if DataFrame is valid
    if df is None or len(df) == 0:
        return data_summary
    
    # Target distribution (assuming 'dropout' is the target column)
    target_column = None
    for col in df.columns:
        if col.lower() in ['dropout', 'dropped_out', 'drop_out', 'target']:
            target_column = col
            break
    
    if target_column and df[target_column].dtype.name in ['int64', 'float64', 'bool']:
        # For binary target, create distribution data
        target_counts = df[target_column].value_counts().to_dict()
        # Convert numpy.int64/float64 keys to native Python types
        target_counts_serializable = {}
        for k, v in target_counts.items():
            key = int(k) if isinstance(k, (np.int64, np.int32)) else float(k) if isinstance(k, (np.float64, np.float32)) else k
            value = int(v) if isinstance(v, (np.int64, np.int32)) else float(v) if isinstance(v, (np.float64, np.float32)) else v
            target_counts_serializable[key] = value
            
        data_summary['target_distribution'] = {
            'labels': [int(k) if isinstance(k, (np.int64, np.int32)) else float(k) if isinstance(k, (np.float64, np.float32)) else k 
                      for k in target_counts.keys()],
            'counts': [int(v) if isinstance(v, (np.int64, np.int32)) else float(v) if isinstance(v, (np.float64, np.float32)) else v 
                      for v in target_counts.values()]
        }
    
    # Get numeric columns for correlation matrix
    numeric_df = df.select_dtypes(include=['number'])
    if len(numeric_df.columns) > 1:  # Need at least 2 columns for correlation
        # Compute correlation matrix
        corr_matrix = numeric_df.corr().round(2)
        
        # Prepare correlation data for heatmap
        # Only include the top 10 correlated features if there are many
        if len(corr_matrix) > 10:
            # Sum the absolute values of correlations for each feature
            corr_sum = corr_matrix.abs().sum().sort_values(ascending=False)
            top_features = corr_sum.index[:10]
            corr_matrix = corr_matrix.loc[top_features, top_features]
        
        # Convert numpy values to native Python types for JSON serialization
        serializable_data = []
        for row in corr_matrix.values.tolist():
            serializable_row = []
            for val in row:
                if isinstance(val, (np.int64, np.int32)):
                    serializable_row.append(int(val))
                elif isinstance(val, (np.float64, np.float32)):
                    serializable_row.append(float(val))
                else:
                    serializable_row.append(val)
            serializable_data.append(serializable_row)
            
        data_summary['correlation'] = {
            'labels': corr_matrix.columns.tolist(),
            'data': serializable_data
        }
    
    # Age distribution (if available)
    if 'age' in df.columns and pd.api.types.is_numeric_dtype(df['age']):
        age_counts = df['age'].value_counts().sort_index()
        data_summary['age_distribution'] = {
            'labels': [int(k) if isinstance(k, (np.int64, np.int32)) else float(k) if isinstance(k, (np.float64, np.float32)) else k 
                      for k in age_counts.index.tolist()],
            'counts': [int(v) if isinstance(v, (np.int64, np.int32)) else float(v) if isinstance(v, (np.float64, np.float32)) else v 
                      for v in age_counts.values.tolist()]
        }
    
    # Gender distribution (if available)
    if 'gender' in df.columns:
        gender_counts = df['gender'].value_counts()
        data_summary['gender_distribution'] = {
            'labels': gender_counts.index.tolist(),
            'counts': [int(v) if isinstance(v, (np.int64, np.int32)) else float(v) if isinstance(v, (np.float64, np.float32)) else v 
                      for v in gender_counts.values.tolist()]
        }
    
    # GPA distribution (if available)
    if 'gpa' in df.columns and pd.api.types.is_numeric_dtype(df['gpa']):
        # Create GPA ranges
        gpa_bins = [0, 1, 2, 3, 4]
        gpa_labels = ['0-1', '1-2', '2-3', '3-4']
        gpa_counts = pd.cut(df['gpa'], bins=gpa_bins, labels=gpa_labels).value_counts().sort_index()
        
        data_summary['gpa_distribution'] = {
            'labels': gpa_counts.index.tolist(),
            'counts': [int(v) if isinstance(v, (np.int64, np.int32)) else float(v) if isinstance(v, (np.float64, np.float32)) else v 
                      for v in gpa_counts.values.tolist()]
        }
    
    return data_summary
