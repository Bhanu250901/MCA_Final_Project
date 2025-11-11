# Importing all required Python libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler, LabelEncoder
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.decomposition import PCA
from sklearn.cluster import DBSCAN
from sklearn.neighbors import KernelDensity
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from math import sqrt
from xgboost import XGBRegressor
import os
from flask import Flask, render_template, request, redirect, url_for, session

# Initialize Flask app
app = Flask(__name__)
app.secret_key = 'welcome'

# Initialize scalers
scaler = MinMaxScaler(feature_range=(0, 1))
scaler1 = StandardScaler()

# Load and preprocess dataset
try:
    dataset = pd.read_csv("Dataset/SRFG-v1.csv", nrows=10000)
except FileNotFoundError:
    print("Error: Dataset/SRFG-v1.csv not found. Please ensure the file exists in the Dataset folder.")
    exit(1)

# Convert datetime to numeric values
dataset['time'] = pd.to_datetime(dataset['time'])
dataset['year'] = dataset['time'].dt.year
dataset['month'] = dataset['time'].dt.month
dataset['day'] = dataset['time'].dt.day
dataset['hour'] = dataset['time'].dt.hour
dataset['minute'] = dataset['time'].dt.minute
dataset['second'] = dataset['time'].dt.second

# Encode categorical columns
label_encoder = []
for col in dataset.columns:
    if dataset[col].dtype == 'object':
        le = LabelEncoder()
        dataset[col] = le.fit_transform(dataset[col].astype(str))
        label_encoder.append([col, le])

# Handle missing values
dataset.fillna(0, inplace=True)

# Prepare features and target
Y = dataset['netmode'].ravel()
Y1 = dataset['datarate'].ravel()
dataset.drop(['time', 'netmode', 'datarate'], axis=1, inplace=True)
X = dataset.values

# Normalize features
X = scaler.fit_transform(X)

# Feature selection using SelectKBest
selector = SelectKBest(chi2, k=20)
X = selector.fit_transform(X, Y)

# Dimensionality reduction using PCA
pca = PCA(n_components=15)
X = pca.fit_transform(X)

# Apply DBSCAN clustering
dbscan = DBSCAN(eps=0.9, min_samples=8)
labels = dbscan.fit_predict(X)

# Kernel Density Estimation for cluster selection
unique_labels = np.unique(labels)
choosen_cluster = []
choosen_labels = []
for label in unique_labels:
    if label == -1:  # Skip noise points
        continue
    cluster_data = X[labels == label]
    YY = Y1[labels == label]
    kde = KernelDensity(bandwidth=0.5).fit(cluster_data)
    density = kde.score_samples(cluster_data)
    choosen_cluster.append(cluster_data)
    choosen_labels.append(YY)

# Select cluster with highest similarity
similarity = 100000
selected = -1
for i in range(len(choosen_cluster)):
    cluster1 = choosen_cluster[i]
    for j in range(i + 1, len(choosen_cluster)):
        cluster2 = choosen_cluster[j]
        sim = cosine_similarity(cluster1, cluster2)
        if np.mean(sim) < similarity:
            similarity = np.mean(sim)
            selected = i

if selected == -1:
    print("Error: No valid clusters selected. Check DBSCAN parameters.")
    exit(1)

X = choosen_cluster[selected]
Y = choosen_labels[selected]

# Scale target variable
Y = Y.reshape(-1, 1)
Y = scaler1.fit_transform(Y)

# Save or load processed data
X_path = 'model/X.npy'
Y_path = 'model/Y.npy'
if not os.path.exists('model'):
    os.makedirs('model')

if os.path.exists(X_path) and os.path.exists(Y_path):
    X = np.load(X_path)
    Y = np.load(Y_path)
    print("Loaded pre-existing X and Y data.")
else:
    np.save(X_path, X)
    np.save(Y_path, Y)
    print("Saved X and Y data.")

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
print("Train & Test Dataset Split")
print("Total records found in selected cluster =", X.shape[0])
print("Total features found in selected cluster =", X.shape[1])
print("70% records used to train algorithms:", X_train.shape[0])
print("30% records used to test algorithms:", X_test.shape[0])

# Initialize performance metrics
rsquare = []
mape = []
rmse = []

# Function to calculate metrics
def calculateMetrics(algorithm, predict, test_labels):
    mape_error = mean_absolute_error(test_labels, predict)
    r2_scores = r2_score(test_labels, predict)
    rmse_error = sqrt(mean_squared_error(test_labels, predict))
    rsquare.append(r2_scores)
    mape.append(mape_error)
    rmse.append(rmse_error)
    print(f"{algorithm} - R2 Score: {r2_scores}, MAPE: {mape_error}, RMSE: {rmse_error}")

# Train XGBoost
xgboost = XGBRegressor(n_estimators=200)
xgboost.fit(X_train, y_train.ravel())
predict = xgboost.predict(X_test)
calculateMetrics("XGBoost", predict, y_test)

# Flask Routes
@app.route('/', methods=['GET', 'POST'])
def index():
    return render_template('index.html', msg='')

@app.route('/index', methods=['GET', 'POST'])
def index1():
    return render_template('index.html', msg='')

@app.route('/About')
def About():
    return render_template('About.html')

@app.route('/contact')
def contact():
    return render_template('contact.html')

@app.route('/UserLogin')
def UserLogin():
    return render_template('UserLogin.html', msg='')

@app.route('/UserLoginAction', methods=['POST'])
def UserLoginAction():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        if username == "user" and password == "user123":
            session['username'] = username
            return redirect(url_for('UserDashboard'))
        else:
            return render_template('UserLogin.html', msg='Invalid credentials')

@app.route('/UserDashboard')
def UserDashboard():
    if 'username' in session:
        return render_template('UserDashboard.html', username=session['username'])
    return redirect(url_for('UserLogin'))

@app.route('/UserLogout')
def UserLogout():
    session.pop('username', None)
    return redirect(url_for('index'))

@app.route('/AdminLogin', methods=['GET', 'POST'])
def AdminLogin():
    return render_template('AdminLogin.html', msg='')

@app.route('/AdminLoginAction', methods=['GET', 'POST'])
def AdminLoginAction():
    if request.method == 'POST' and 't1' in request.form and 't2' in request.form:
        user = request.form['t1']
        password = request.form['t2']
        if user == "admin" and password == "admin":
            return render_template('AdminScreen.html', msg="Welcome " + user)
        else:
            return render_template('AdminLogin.html', msg="Invalid login details")

@app.route('/Logout')
def Logout():
    return render_template('index.html', msg='')

@app.route('/Predict', methods=['GET', 'POST'])
def predictView():
    return render_template('Predict.html', msg='')

@app.route('/PredictAction', methods=['GET', 'POST'])
def PredictAction():
    try:
        test_data = pd.read_csv("Dataset/testData.csv")
        temp = test_data.values
        test_data['time'] = pd.to_datetime(test_data['time'])
        test_data['year'] = test_data['time'].dt.year
        test_data['month'] = test_data['time'].dt.month
        test_data['day'] = test_data['time'].dt.day
        test_data['hour'] = test_data['time'].dt.hour
        test_data['minute'] = test_data['time'].dt.minute
        test_data['second'] = test_data['time'].dt.second

        for i in range(len(label_encoder)):
            le = label_encoder[i]
            column = le[0]
            try:
                test_data[column] = pd.Series(le[1].transform(test_data[column].astype(str)))
            except ValueError:
                test_data[column] = 0

        test_data.fillna(0, inplace=True)
        test_data.drop(['time', 'netmode', 'datarate'], axis=1, inplace=True)
        test_data = test_data.values
        test_data = scaler.transform(test_data)
        test_data = selector.transform(test_data)
        test_data = pca.transform(test_data)

        predict = xgboost.predict(test_data)
        predict = predict.reshape(-1, 1)
        predict = scaler1.inverse_transform(predict)

        output = ""
        for i in range(len(predict)):
            output += f"Test Data = {temp[i]} Forecasted Cellular Traffic Demand = {predict[i,0]}<br/><br/>"
        return render_template('Predict.html', msg=output)
    except Exception as e:
        return render_template('Predict.html', msg=f'Error: {str(e)}')

if __name__ == '__main__':
    app.run(debug=True)