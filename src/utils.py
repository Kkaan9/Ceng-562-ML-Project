import pandas as pd
from sklearn.preprocessing import LabelEncoder, LabelBinarizer, OrdinalEncoder
from sklearn.model_selection import train_test_split

def load_and_preprocess_data(filepath="./data/bank-additional-full.csv"):
    # 1. LOAD DATA
    data = pd.read_csv(filepath, sep=';')

    # 2. PREPROCESSING
    label_encoder = LabelEncoder()
    label_binarizer = LabelBinarizer()

    # Encode 'job' column (Ordinal)
    job_order = [['unknown','unemployed','student','retired','housemaid','services','blue-collar','technician','self-employed','management','admin.','entrepreneur']]
    ordinal_encoder_job = OrdinalEncoder(categories=job_order)
    data['job'] = ordinal_encoder_job.fit_transform(data[['job']])

    # Encode 'marital' column
    data['marital'] = label_encoder.fit_transform(data['marital'])
    
    # Encode 'education' column (Ordinal)
    education_order = [['illiterate','unknown','basic.4y','basic.6y','basic.9y','high.school','university.degree','professional.course']]
    ordinal_encoder_education = OrdinalEncoder(categories=education_order)
    data['education'] = ordinal_encoder_education.fit_transform(data[['education']])

    # Encode 'default' column
    default_order = [['no','unknown','yes']]
    ordinal_encoder_default = OrdinalEncoder(categories=default_order)
    data['default'] = ordinal_encoder_default.fit_transform(data[['default']])

    # Encode 'housing' column
    housing_order = [['no','unknown','yes']]
    ordinal_encoder_housing = OrdinalEncoder(categories=housing_order)
    data['housing'] = ordinal_encoder_housing.fit_transform(data[['housing']])

    # Encode 'loan' column
    loan_order = [['no','unknown','yes']]
    ordinal_encoder_loan = OrdinalEncoder(categories=loan_order)
    data['loan'] = ordinal_encoder_loan.fit_transform(data[['loan']])

    # Encode 'contact' column
    data['contact'] = label_binarizer.fit_transform(data['contact'])

    # Encode temporal columns
    data['month'] = label_encoder.fit_transform(data['month'])
    data['day_of_week'] = label_encoder.fit_transform(data['day_of_week'])

    # Encode 'poutcome' column
    poutcome_order = [['nonexistent','failure','success']]
    ordinal_encoder_poutcome = OrdinalEncoder(categories=poutcome_order)
    data['poutcome'] = ordinal_encoder_poutcome.fit_transform(data[['poutcome']])
    
    # Feature Engineering
    data['duration_square'] = data['duration'] ** 2
    
    # Drop redundant column
    data = data.drop(columns='nr.employed')

    # Target Variable Encoding
    label_binarizer_y = LabelBinarizer()
    data['y'] = label_binarizer_y.fit_transform(data['y'])

    # 3. TRAIN-TEST SPLIT
    X = data.drop(columns='y', axis=1)
    Y = data['y']

    # Split the data (80% Train, 20% Test)
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.20, random_state=15)
    
    return X_train, X_test, Y_train, Y_test