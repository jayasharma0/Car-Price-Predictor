from flask import Flask, render_template, request
import pandas as pd
import pickle

app = Flask(__name__)

model = pickle.load(open('CarPricePredictor.pkl','rb'))

car = pd.read_csv("Cleaned_Car_data.csv")

companies = sorted(car['company'].unique())
fuel_types = sorted(car['fuel_type'].unique())
years = sorted(car['year'].unique())

@app.route('/')
def index():
    return render_template(
        'index.html',
        companies=companies,
        fuel_types=fuel_types,
        years=years
    )

@app.route('/predict', methods=['POST'])
def predict():

    company = request.form.get('company')
    name = request.form.get('name')
    year = int(request.form.get('year'))
    kms_driven = int(request.form.get('kms_driven'))
    fuel_type = request.form.get('fuel_type')

    input_df = pd.DataFrame({
        'name':[name],
        'company':[company],
        'year':[year],
        'kms_driven':[kms_driven],
        'fuel_type':[fuel_type]
    })

    prediction = model.predict(input_df)

    return render_template(
        'index.html',
        prediction=round(prediction[0],2),
        companies=companies,
        fuel_types=fuel_types,
        years=years
    )

if __name__ == '__main__':
    app.run(debug=True)