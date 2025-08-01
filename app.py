import pickle
from flask import Flask, request, jsonify, render_template
import numpy as np

app = Flask(__name__)

# Load the saved models
with open('Models/model_xgb.pkl', 'rb') as f:
    model = pickle.load(f)
with open('Models/count_vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)
with open('Models/scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get the text from the POST request
        text = request.form['text']
        
        # Transform the text using vectorizer
        text_vectorized = vectorizer.transform([text])
        
        # Scale the features
        text_scaled = scaler.transform(text_vectorized.toarray())
        
        # Make prediction
        prediction = model.predict(text_scaled)
        prob = model.predict_proba(text_scaled)
        
        # Debug prints
        print(f"Raw prediction: {prediction}")
        print(f"Probability: {prob}")
        
        # Get prediction probability and confidence
        confidence = np.max(prob) * 100
        
        # Map prediction to sentiment (1 is positive in the training data)
        sentiment = 'Positive' if prediction[0] == 1 else 'Negative'
        
        response_data = {
            'sentiment': sentiment,
            'confidence': f'{confidence:.2f}%',
            'text': text,
            'debug_info': {
                'raw_prediction': int(prediction[0]),
                'probabilities': prob.tolist()
            }
        }
        
        return jsonify(response_data)
        
    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True)