from django.shortcuts import render
import pandas as pd
from sklearn.linear_model import LinearRegression
import numpy as np

def predict_any_csv(request):
    original_data_table = None
    accuracy = None
    error = None
    single_prediction = None
    
    if request.method == 'POST' and request.FILES.get('csv_file'):
        uploaded_file = request.FILES['csv_file']
        target_col = request.POST.get('target_col')
        predictor_1 = request.POST.get('predictor_1')
        predictor_2 = request.POST.get('predictor_2')
        val_1 = request.POST.get('val_1')
        val_2 = request.POST.get('val_2')

        predictors = [predictor_1, predictor_2]
        
        try:
            # Convert user inputs to floats
            val_1 = float(val_1)
            val_2 = float(val_2)
            
            # 1. Read the CSV
            df = pd.read_csv(uploaded_file)
            
            # Clean data: drop any rows with missing values to prevent crashes
            df = df.dropna()
            
            if target_col not in df.columns:
                error = f"Target column '{target_col}' not found in the uploaded CSV."
                return render(request, 'index.html', {'error': error})

            # Check if all predictors exist in dataset
            for pred in predictors:
                if pred not in df.columns:
                    error = f"Predictor column '{pred}' not found in the uploaded CSV."
                    return render(request, 'index.html', {'error': error})
            
            # 2. Separate Features (X) and Target (y)
            y = df[target_col]
            X = df[predictors]
            
            # 3. Universal Encoding (for any text categories)
            X_encoded = pd.get_dummies(X, drop_first=True)
            
            # 4. Train the MLR model dynamically
            model = LinearRegression()
            model.fit(X_encoded, y)
            
            # Calculate R-squared score (Accuracy)
            r2_score = model.score(X_encoded, y)
            accuracy = round(r2_score * 100, 2)
            
            # 5. Make a single prediction based on user input values
            input_data = pd.DataFrame({predictor_1: [val_1], predictor_2: [val_2]})
            input_encoded = pd.get_dummies(input_data)
            
            # Align columns to match the training data layout precisely 
            input_encoded = input_encoded.reindex(columns=X_encoded.columns, fill_value=0)
            
            predicted_value = model.predict(input_encoded)[0]
            single_prediction = round(predicted_value, 2)
            
        except ValueError:
            error = "Please make sure you entered valid numeric values for the predictors."
        except Exception as e:
            error = f"An error occurred while processing the data: {str(e)}"
            
    return render(request, 'index.html', {
        'single_prediction': single_prediction, 
        'target_col': request.POST.get('target_col', ''),
        'accuracy': accuracy, 
        'error': error
    })

def preview_csv(request):
    """AJAX endpoint to preview the first 50 rows of a CSV file instantly."""
    from django.http import HttpResponse
    
    if request.method == 'POST' and request.FILES.get('csv_file'):
        try:
            uploaded_file = request.FILES['csv_file']
            df = pd.read_csv(uploaded_file, nrows=50) # Limit to 50 rows for speed
            html_table = df.to_html(index=False, border=1)
            return HttpResponse(html_table)
        except Exception as e:
            return HttpResponse(f"<p style='color:red;'>Error reading CSV: {str(e)}</p>")
            
    return HttpResponse("")