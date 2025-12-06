#-------------------------------------------------------------------------
# AUTHOR: Nicholas Hoang
# FILENAME: naive_bayes.py
# SPECIFICATION: Naive Bayes classifier with grid search for weather data
# FOR: CS 4440- Assignment #4
# TIME SPENT: 3 hours
#-----------------------------------------------------------*/

#importing some Python libraries
from sklearn.naive_bayes import GaussianNB
import csv

#11 classes after discretization
classes = [i for i in range(-22, 40, 6)]

s_values = [0.1, 0.001, 0.0001, 0.00001, 0.000001, 0.0000001, 0.00000001, 0.000000001, 0.0000000001]

#reading the training data
X_training = []
y_training = []

with open('weather_training.csv', 'r') as csvfile:
    reader = csv.reader(csvfile)
    next(reader)  # skip header
    for row in reader:
        # Features: Humidity, Wind Speed, Wind Bearing, Visibility, Pressure
        X_training.append([float(row[1]), float(row[2]), float(row[3]), 
                          float(row[4]), float(row[5])])
        y_training.append(float(row[6]))  # Temperature

#update the training class values according to the discretization (11 values only)
for i in range(len(y_training)):
    temp = y_training[i]
    # Find the closest discretized class
    min_diff = float('inf')
    closest_class = classes[0]
    for c in classes:
        diff = abs(temp - c)
        if diff < min_diff:
            min_diff = diff
            closest_class = c
    y_training[i] = closest_class

#reading the test data
X_test = []
y_test = []
y_test_original = []  # Keep original values for accuracy calculation

with open('weather_test.csv', 'r') as csvfile:
    reader = csv.reader(csvfile)
    next(reader)  # skip header
    for row in reader:
        # Features: Humidity, Wind Speed, Wind Bearing, Visibility, Pressure
        X_test.append([float(row[1]), float(row[2]), float(row[3]), 
                      float(row[4]), float(row[5])])
        y_test_original.append(float(row[6]))  # Original temperature

#update the test class values according to the discretization (11 values only)
for temp in y_test_original:
    # Find the closest discretized class
    min_diff = float('inf')
    closest_class = classes[0]
    for c in classes:
        diff = abs(temp - c)
        if diff < min_diff:
            min_diff = diff
            closest_class = c
    y_test.append(closest_class)

#loop over the hyperparameter value (s)
highest_accuracy = 0
best_s = 0

for s in s_values:
    #fitting the naive_bayes to the data
    clf = GaussianNB(var_smoothing=s)
    clf = clf.fit(X_training, y_training)

    #make the naive_bayes prediction for each test sample and start computing its accuracy
    #the prediction should be considered correct if the output value is [-15%,+15%] distant from the real output values
    #to calculate the % difference between the prediction and the real output values use: 100*(|predicted_value - real_value|)/real_value))
    correct = 0
    total = len(X_test)
    
    for i in range(total):
        prediction = clf.predict([X_test[i]])[0]
        real_value = y_test_original[i]
        
        # Calculate percentage difference
        if real_value != 0:
            percent_diff = 100 * (abs(prediction - real_value) / abs(real_value))
        else:
            # If real value is 0, check if prediction is within absolute range
            percent_diff = abs(prediction - real_value)
        
        # Check if within 15% tolerance
        if percent_diff <= 15:
            correct += 1
    
    accuracy = correct / total

    # check if the calculated accuracy is higher than the previously one calculated. If so, update the highest accuracy and print it together
    # with the Naive Bayes hyperparameters. Example: "Highest Naive Bayes accuracy so far: 0.32, Parameters: s=0.1
    if accuracy > highest_accuracy:
        highest_accuracy = accuracy
        best_s = s
        print(f"Highest Naive Bayes accuracy so far: {highest_accuracy}")
        print(f"Parameter: s = {best_s}")