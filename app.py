import os
import io
import json
import pandas as pd
from flask import Flask, render_template, request, jsonify, send_file, Response
from utils.predictor import FakeAccountPredictor

app = Flask(__name__)
app.config['SECRET_KEY'] = 'instagram-fake-account-ml-secret-key-2026'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB max upload limit

# Initialize ML Predictor engine
predictor = None
try:
    predictor = FakeAccountPredictor(model_dir='model')
    print("[+] ML Predictor successfully loaded!")
except Exception as e:
    print(f"[!] Warning: Could not initialize Predictor: {e}")

@app.route('/')
def index():
    metrics = predictor.metrics if predictor else {}
    return render_template('index.html', metrics=metrics)

@app.route('/predict', methods=['POST'])
def predict():
    if not predictor:
        return jsonify({'error': 'ML Model not initialized. Please train the model.'}), 500
        
    try:
        data = request.json if request.is_json else request.form.to_dict()
        result = predictor.predict_single(data)
        return jsonify({'success': True, 'data': result})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400

@app.route('/batch-predict', methods=['POST'])
def batch_predict():
    if not predictor:
        return jsonify({'error': 'ML Model not initialized'}), 500
        
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
        
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
        
    if not file.filename.endswith('.csv'):
        return jsonify({'error': 'Only CSV files are supported'}), 400
        
    try:
        df_upload = pd.read_csv(file)
        df_result, summary = predictor.predict_batch(df_upload)
        
        # Convert first 50 rows to dict for front-end preview table
        preview_records = df_result.head(50).to_dict(orient='records')
        
        # Buffer full result CSV for client download
        csv_buffer = io.StringIO()
        df_result.to_csv(csv_buffer, index=False)
        csv_data = csv_buffer.getvalue()
        
        return jsonify({
            'success': True,
            'summary': summary,
            'preview': preview_records,
            'csv_data': csv_data,
            'columns': list(df_result.columns)
        })
    except Exception as e:
        return jsonify({'success': False, 'error': f"Error processing CSV: {str(e)}"}), 400

@app.route('/download-sample-csv')
def download_sample_csv():
    sample_path = os.path.join('data', 'sample_test_accounts.csv')
    if os.path.exists(sample_path):
        return send_file(sample_path, as_attachment=True, download_name='instagram_sample_accounts.csv', mimetype='text/csv')
    return jsonify({'error': 'Sample CSV not found'}), 404

@app.route('/api/metrics', methods=['GET'])
def get_metrics():
    if predictor and predictor.metrics:
        return jsonify({'success': True, 'metrics': predictor.metrics})
    return jsonify({'error': 'Metrics unavailable'}), 404

@app.route('/api/v1/predict', methods=['POST'])
def api_v1_predict():
    """
    Developer REST API endpoint for integration.
    Expects JSON payload with account metrics.
    """
    if not predictor:
        return jsonify({'status': 'error', 'message': 'ML Model not initialized'}), 500
        
    data = request.get_json(silent=True)
    if not data:
        return jsonify({'status': 'error', 'message': 'Invalid or missing JSON payload'}), 400
        
    try:
        result = predictor.predict_single(data)
        return jsonify({
            'status': 'success',
            'api_version': 'v1.0',
            'prediction': result['prediction'],
            'is_fake': bool(result['is_fake']),
            'confidence_score_%': result['fake_probability'],
            'risk_classification': result['risk_level'],
            'explanations': result['explanations']
        }), 200
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print(f"[+] Instagram Fake Account Predictor running at http://127.0.0.1:{port}")
    app.run(host='0.0.0.0', port=port, debug=True)
