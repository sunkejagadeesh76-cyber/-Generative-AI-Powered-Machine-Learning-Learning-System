"""
LearnSphere: Generative AI-Powered Machine Learning Learning System
Category: GenerativeAI
Description: AI-driven learning platform delivers personalized ML education through text,
             code, audio, and visual explanations. It adapts content to user learning styles,
             making complex ML concepts easier to understand.
Skills: Python, Flask
"""
import sys
import importlib.util

try:
    from flask import Flask, render_template, request
except ImportError:
    print("\nERROR: Flask is not installed.")
    print(f"Fix it by running: {sys.executable} -m pip install flask\n")
    sys.exit(1)

app = Flask(__name__)

VERSION = "LEARNSPHERE_V3_FINAL"
ACRONYMS = ["svm", "cnn", "rnn", "lstm", "gan", "nlp", "pca", "svd", "lda", "roc", "auc", "bert", "knn", "mse", "mae", "rmse"]

def format_title(t):
    return t.upper() if t.lower() in ACRONYMS else t.title()

def check_library(lib_name):
    if not lib_name:
        return True
    return importlib.util.find_spec(lib_name) is not None

# ============================================================
# MASTER KNOWLEDGE BASE — 50+ Expert ML Topics
# ============================================================
ML_KNOWLEDGE_BASE = {
    "machine learning": {
        "explanation": "Machine Learning (ML) is a branch of Artificial Intelligence that enables computers to learn from data and improve their performance over time without being explicitly programmed. It uses statistical methods to find patterns in large datasets and make decisions or predictions.",
        "code": "from sklearn.model_selection import train_test_split\nfrom sklearn.linear_model import LogisticRegression\n\n# Load your data\nX_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)\nmodel = LogisticRegression()\nmodel.fit(X_train, y_train)\nprint('Accuracy:', model.score(X_test, y_test))",
        "visual": "A diagram showing raw data flowing into a Machine Learning model, which then outputs predictions. Includes a feedback loop where predictions are evaluated and the model improves over time.",
        "lib": "sklearn"
    },
    "regression": {
        "explanation": "Regression is a supervised learning technique used to predict continuous numerical values. It models the relationship between a dependent variable and one or more independent variables.",
        "code": "from sklearn.linear_model import LinearRegression\nmodel = LinearRegression()\nmodel.fit(X_train, y_train)\npredictions = model.predict(X_test)",
        "visual": "A scatter plot with a straight line (the regression line) passing through the center of the data points, showing the best fit.",
        "lib": "sklearn"
    },
    "logistic regression": {
        "explanation": "Logistic Regression is used for binary classification, estimating the probability of a categorical dependent variable using a logistic function.",
        "code": "from sklearn.linear_model import LogisticRegression\nmodel = LogisticRegression()\nmodel.fit(X_train, y_train)",
        "visual": "An S-shaped curve (Sigmoid) that maps input values to a probability between 0 and 1.",
        "lib": "sklearn"
    },
    "linear regression": {
        "explanation": "Linear Regression models the relationship between two variables by fitting a linear equation to observed data.",
        "code": "from sklearn.linear_model import LinearRegression\nmodel = LinearRegression()\nmodel.fit(X_train, y_train)",
        "visual": "A 2D graph showing data points and a straight line that minimizes the distance between the points and the line.",
        "lib": "sklearn"
    },
    "lasso": {
        "explanation": "Lasso Regression performs both variable selection and regularization (L1) to enhance the prediction accuracy and interpretability of the model.",
        "code": "from sklearn.linear_model import Lasso\nmodel = Lasso(alpha=0.1)\nmodel.fit(X_train, y_train)",
        "visual": "A diamond-shaped constraint region where the cost function is minimized, often setting some coefficients exactly to zero.",
        "lib": "sklearn"
    },
    "ridge": {
        "explanation": "Ridge Regression uses L2 regularization to prevent overfitting by adding a penalty term proportional to the square of the magnitude of coefficients.",
        "code": "from sklearn.linear_model import Ridge\nmodel = Ridge(alpha=1.0)\nmodel.fit(X_train, y_train)",
        "visual": "A circular/spherical constraint region that shrinks coefficients toward zero but rarely sets them to exactly zero.",
        "lib": "sklearn"
    },
    "polynomial": {
        "explanation": "Polynomial Regression models the relationship between the independent variable x and the dependent variable y as an nth degree polynomial.",
        "code": "from sklearn.preprocessing import PolynomialFeatures\npoly = PolynomialFeatures(degree=2)\nX_poly = poly.fit_transform(X_train)",
        "visual": "A curved line that twists and turns to follow the pattern of data points more closely than a straight line.",
        "lib": "sklearn"
    },
    "classification": {
        "explanation": "Classification is a supervised learning task where the model predicts the category or class of a given input.",
        "code": "from sklearn.tree import DecisionTreeClassifier\nmodel = DecisionTreeClassifier()\nmodel.fit(X_train, y_train)",
        "visual": "Items grouped into distinct 'buckets' or 'boxes' based on their shared characteristics.",
        "lib": "sklearn"
    },
    "decision tree": {
        "explanation": "Decision Trees use a tree-like structure of decisions and their possible consequences to classify data.",
        "code": "from sklearn.tree import DecisionTreeClassifier\nmodel = DecisionTreeClassifier(max_depth=5)\nmodel.fit(X_train, y_train)",
        "visual": "A flowchart-like diagram starting with a single node that splits into multiple branches until reaching 'leaf' nodes.",
        "lib": "sklearn"
    },
    "random forest": {
        "explanation": "Random Forest is an ensemble of multiple decision trees that work together for more accurate predictions.",
        "code": "from sklearn.ensemble import RandomForestClassifier\nmodel = RandomForestClassifier(n_estimators=100)\nmodel.fit(X_train, y_train)",
        "visual": "Multiple decision trees producing individual results, combined through a majority vote.",
        "lib": "sklearn"
    },
    "svm": {
        "explanation": "Support Vector Machines (SVM) find the optimal hyperplane that separates data into different classes with the maximum margin.",
        "code": "from sklearn.svm import SVC\nmodel = SVC(kernel='rbf')\nmodel.fit(X_train, y_train)",
        "visual": "Two clusters of colored dots separated by a wide road (the margin) with a solid line in the middle.",
        "lib": "sklearn"
    },
    "knn": {
        "explanation": "K-Nearest Neighbors (KNN) classifies a data point based on the majority class of its K closest neighbors.",
        "code": "from sklearn.neighbors import KNeighborsClassifier\nmodel = KNeighborsClassifier(n_neighbors=5)\nmodel.fit(X_train, y_train)",
        "visual": "A central point looking at the nearest colorful dots inside a circle to decide its own color.",
        "lib": "sklearn"
    },
    "naive bayes": {
        "explanation": "Naive Bayes is a probabilistic algorithm based on Bayes' Theorem, assuming independence between features.",
        "code": "from sklearn.naive_bayes import GaussianNB\nmodel = GaussianNB()\nmodel.fit(X_train, y_train)",
        "visual": "A probability table showing how different factors contribute to a final outcome.",
        "lib": "sklearn"
    },
    "xgboost": {
        "explanation": "XGBoost is an optimized gradient boosting library designed for speed and performance, widely used in competitive data science.",
        "code": "import xgboost as xgb\nmodel = xgb.XGBClassifier(n_estimators=100, learning_rate=0.1)\nmodel.fit(X_train, y_train)",
        "visual": "A sequence of trees where each tree focuses on correcting the mistakes of the previous one.",
        "lib": "xgboost"
    },
    "gradient boosting": {
        "explanation": "Gradient Boosting is an ensemble technique that builds models sequentially, with each new model attempting to correct the errors made by the previous ones.",
        "code": "from sklearn.ensemble import GradientBoostingClassifier\nmodel = GradientBoostingClassifier(n_estimators=100)\nmodel.fit(X_train, y_train)",
        "visual": "A series of trees where each subsequent tree is trained on the residual errors of the preceding trees.",
        "lib": "sklearn"
    },
    "lightgbm": {
        "explanation": "LightGBM is a fast, distributed, high performance gradient boosting framework based on decision tree algorithms.",
        "code": "import lightgbm as lgb\nmodel = lgb.LGBMClassifier(n_estimators=100)\nmodel.fit(X_train, y_train)",
        "visual": "A tree growing vertically (leaf-wise) rather than horizontally, making it faster on large datasets.",
        "lib": "lightgbm"
    },
    "catboost": {
        "explanation": "CatBoost is a gradient boosting algorithm that handles categorical features automatically without pre-processing.",
        "code": "from catboost import CatBoostClassifier\nmodel = CatBoostClassifier(iterations=100, verbose=0)\nmodel.fit(X_train, y_train)",
        "visual": "A decision tree that understands text categories like Color or City directly without converting them to numbers first.",
        "lib": "catboost"
    },
    "adaboost": {
        "explanation": "AdaBoost combines multiple weak classifiers to create a strong classifier by focusing more on difficult cases.",
        "code": "from sklearn.ensemble import AdaBoostClassifier\nmodel = AdaBoostClassifier(n_estimators=50)\nmodel.fit(X_train, y_train)",
        "visual": "A series of simple classifiers where misclassified points are magnified so the next classifier focuses on them more.",
        "lib": "sklearn"
    },
    "clustering": {
        "explanation": "Clustering groups similar data points together based on their inherent patterns without prior labels (unsupervised learning).",
        "code": "from sklearn.cluster import KMeans\nmodel = KMeans(n_clusters=3, random_state=42)\nlabels = model.fit_predict(X)",
        "visual": "A cloud of points that slowly organizes into distinct, colored groups (clusters).",
        "lib": "sklearn"
    },
    "k-means": {
        "explanation": "K-Means partitions data into K distinct clusters based on the distance to the cluster center (centroid).",
        "code": "from sklearn.cluster import KMeans\nmodel = KMeans(n_clusters=3)\nmodel.fit(X)\nprint(model.cluster_centers_)",
        "visual": "Stars (centroids) moving around a map until they find the middle of a group of dots.",
        "lib": "sklearn"
    },
    "dbscan": {
        "explanation": "DBSCAN is a density-based algorithm that finds clusters of any shape and identifies outliers (noise).",
        "code": "from sklearn.cluster import DBSCAN\nmodel = DBSCAN(eps=0.5, min_samples=5)\nlabels = model.fit_predict(X)",
        "visual": "A dense group of dots being painted the same color, while isolated dots are left as gray noise.",
        "lib": "sklearn"
    },
    "pca": {
        "explanation": "Principal Component Analysis (PCA) reduces the dimensionality of data while retaining its core patterns.",
        "code": "from sklearn.decomposition import PCA\npca = PCA(n_components=2)\nX_reduced = pca.fit_transform(X)",
        "visual": "A 3D ball of points being flattened into a 2D sheet while keeping its basic shape.",
        "lib": "sklearn"
    },
    "svd": {
        "explanation": "Singular Value Decomposition (SVD) decomposes a matrix into simpler parts, used in compression and recommendation systems.",
        "code": "from sklearn.decomposition import TruncatedSVD\nsvd = TruncatedSVD(n_components=50)\nX_reduced = svd.fit_transform(X)",
        "visual": "A large photo being broken down into a few essential lines and colors that still look like the original.",
        "lib": "sklearn"
    },
    "neural networks": {
        "explanation": "Neural Networks are layers of interconnected nodes that model complex relationships, inspired by the human brain.",
        "code": "from tensorflow.keras.models import Sequential\nfrom tensorflow.keras.layers import Dense\nmodel = Sequential([Dense(128, activation='relu'), Dense(1, activation='sigmoid')])\nmodel.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])",
        "visual": "Layers of neurons connected by lines, with information flowing from input to output.",
        "lib": "tensorflow"
    },
    "deep learning": {
        "explanation": "Deep Learning uses neural networks with many hidden layers to learn features from unstructured data like images and text.",
        "code": "from tensorflow.keras.models import Sequential\nfrom tensorflow.keras.layers import Dense, Dropout\nmodel = Sequential([\n    Dense(256, activation='relu'),\n    Dropout(0.3),\n    Dense(128, activation='relu'),\n    Dense(10, activation='softmax')\n])",
        "visual": "A massive stack of processing layers that progressively understand more complex concepts.",
        "lib": "tensorflow"
    },
    "cnn": {
        "explanation": "Convolutional Neural Networks (CNN) are specialized for processing visual data using mathematical filters.",
        "code": "from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense\nmodel = Sequential([\n    Conv2D(32, (3,3), activation='relu'),\n    MaxPooling2D(2,2),\n    Flatten(),\n    Dense(10, activation='softmax')\n])",
        "visual": "An image passing through a series of grids (filters) that highlight edges, then shapes, then objects.",
        "lib": "tensorflow"
    },
    "rnn": {
        "explanation": "Recurrent Neural Networks (RNN) process sequential data by keeping a memory of previous inputs.",
        "code": "from tensorflow.keras.layers import SimpleRNN, Dense\nfrom tensorflow.keras.models import Sequential\nmodel = Sequential([\n    SimpleRNN(64, input_shape=(timesteps, features)),\n    Dense(1)\n])",
        "visual": "A loop where information flows forward but also feeds back into the same neuron for the next step.",
        "lib": "tensorflow"
    },
    "lstm": {
        "explanation": "Long Short-Term Memory (LSTM) is a type of RNN that can remember information over very long periods using gating mechanisms.",
        "code": "from tensorflow.keras.layers import LSTM, Dense\nmodel = Sequential([\n    LSTM(128, input_shape=(timesteps, features)),\n    Dense(1)\n])",
        "visual": "A pipeline with gates that decide what information to keep and what to throw away as time passes.",
        "lib": "tensorflow"
    },
    "gan": {
        "explanation": "Generative Adversarial Networks (GANs) consist of two networks (Generator and Discriminator) competing to create realistic data.",
        "code": "# Generator creates fake data\n# Discriminator learns to tell real from fake\n# They train together in a minimax game\ngenerator = build_generator()\ndiscriminator = build_discriminator()\n# Training loop alternates between both",
        "visual": "A forger trying to create fake art and a detective trying to spot the fake, making both better over time.",
        "lib": "tensorflow"
    },
    "transformer": {
        "explanation": "Transformers use Attention mechanisms to process entire sequences of text at once, rather than one word at a time.",
        "code": "from transformers import BertTokenizer, BertModel\ntokenizer = BertTokenizer.from_pretrained('bert-base-uncased')\nmodel = BertModel.from_pretrained('bert-base-uncased')",
        "visual": "A sentence where every word has lines connecting it to every other word, showing its relationships.",
        "lib": "transformers"
    },
    "bert": {
        "explanation": "BERT is a Transformer-based model pre-trained to understand the context of words by looking at both left and right directions simultaneously.",
        "code": "from transformers import pipeline\nclassifier = pipeline('sentiment-analysis')\nresult = classifier('LearnSphere is amazing!')\nprint(result)",
        "visual": "A sentence with a blank word, and arrows pointing from all other words to fill in the blank.",
        "lib": "transformers"
    },
    "nlp": {
        "explanation": "Natural Language Processing (NLP) bridges the gap between human communication and computer understanding, enabling machines to read, understand, and derive meaning from text.",
        "code": "from sklearn.feature_extraction.text import TfidfVectorizer\nvectorizer = TfidfVectorizer(max_features=5000)\nX = vectorizer.fit_transform(corpus)",
        "visual": "A stream of words being turned into numbers (vectors) that a computer can calculate.",
        "lib": "sklearn"
    },
    "computer vision": {
        "explanation": "Computer Vision enables systems to derive meaningful information from visual inputs like images and videos.",
        "code": "import cv2\nimage = cv2.imread('photo.jpg')\nedges = cv2.Canny(image, 100, 200)\ncv2.imwrite('edges.jpg', edges)",
        "visual": "A laptop screen seeing a person and drawing a green box around their face.",
        "lib": "opencv-python"
    },
    "reinforcement learning": {
        "explanation": "Reinforcement Learning is about training agents to take actions in an environment to maximize cumulative rewards.",
        "code": "import gym\nenv = gym.make('CartPole-v1')\nstate = env.reset()\nfor _ in range(1000):\n    action = env.action_space.sample()\n    state, reward, done, info = env.step(action)\n    if done:\n        state = env.reset()",
        "visual": "A robot in a maze getting a reward (+1) for finding the exit and a penalty (-1) for hitting a wall.",
        "lib": "gym"
    },
    "time series": {
        "explanation": "Time Series analysis involves analyzing data points collected sequentially over time to predict future trends.",
        "code": "from statsmodels.tsa.arima.model import ARIMA\nmodel = ARIMA(data, order=(5, 1, 0))\nresults = model.fit()\nforecast = results.forecast(steps=10)",
        "visual": "A zigzagging line on a graph (like stock prices) with a dotted line extending into the future.",
        "lib": "statsmodels"
    },
    "overfitting": {
        "explanation": "Overfitting happens when a model is too complex and learns the noise in the training data rather than the underlying pattern, causing poor performance on new data.",
        "code": "from tensorflow.keras.layers import Dropout\nfrom sklearn.model_selection import cross_val_score\n# Add Dropout to neural networks\nmodel.add(Dropout(0.5))\n# Use cross-validation to detect\nscores = cross_val_score(clf, X, y, cv=5)",
        "visual": "A line that zigzags perfectly through every single dot in the training set but fails on new data.",
        "lib": "sklearn"
    },
    "cross validation": {
        "explanation": "Cross-validation splits the data into multiple parts to ensure the model performs well on all sections, giving a reliable estimate of model performance.",
        "code": "from sklearn.model_selection import cross_val_score\nfrom sklearn.linear_model import LogisticRegression\nmodel = LogisticRegression()\nscores = cross_val_score(model, X, y, cv=5)\nprint(f'Average Score: {scores.mean():.2f}')",
        "visual": "A bar representing data, chopped into pieces, where each piece takes a turn being the test set.",
        "lib": "sklearn"
    },
    "accuracy": {
        "explanation": "Accuracy measures the proportion of correct predictions out of the total number of cases examined.",
        "code": "from sklearn.metrics import accuracy_score\ny_pred = model.predict(X_test)\nacc = accuracy_score(y_test, y_pred)\nprint(f'Accuracy: {acc:.2%}')",
        "visual": "A target board where arrows are hitting the bullseye.",
        "lib": "sklearn"
    },
    "precision": {
        "explanation": "Precision measures the accuracy of positive predictions — out of all predicted positives, how many are actually positive.",
        "code": "from sklearn.metrics import precision_score\nprec = precision_score(y_test, y_pred)\nprint(f'Precision: {prec:.2%}')",
        "visual": "A filter that only lets gold through, ensuring high capture quality.",
        "lib": "sklearn"
    },
    "recall": {
        "explanation": "Recall measures the ability to find all positive instances — out of all actual positives, how many were correctly identified.",
        "code": "from sklearn.metrics import recall_score\nrec = recall_score(y_test, y_pred)\nprint(f'Recall: {rec:.2%}')",
        "visual": "A wide net being cast into the sea to catch every single fish possible.",
        "lib": "sklearn"
    },
    "f1-score": {
        "explanation": "F1-Score is the harmonic mean of Precision and Recall, providing a single score that balances both metrics.",
        "code": "from sklearn.metrics import f1_score\nf1 = f1_score(y_test, y_pred)\nprint(f'F1 Score: {f1:.2%}')",
        "visual": "A scale perfectly balanced between two weights (Precision and Recall).",
        "lib": "sklearn"
    },
    "mse": {
        "explanation": "Mean Squared Error (MSE) measures the average of the squares of the errors between predicted and actual values.",
        "code": "from sklearn.metrics import mean_squared_error\nmse = mean_squared_error(y_test, y_pred)\nprint(f'MSE: {mse:.4f}')",
        "visual": "Squares drawn on each error, calculating their total combined area.",
        "lib": "sklearn"
    },
    "rmse": {
        "explanation": "Root Mean Squared Error (RMSE) is the square root of MSE, giving error in the same units as the original data.",
        "code": "import numpy as np\nfrom sklearn.metrics import mean_squared_error\nrmse = np.sqrt(mean_squared_error(y_test, y_pred))\nprint(f'RMSE: {rmse:.4f}')",
        "visual": "A standard measurement of how far, on average, predictions are from reality.",
        "lib": "sklearn"
    },
    "mae": {
        "explanation": "Mean Absolute Error (MAE) measures the average absolute difference between predicted and actual values, less sensitive to outliers than MSE.",
        "code": "from sklearn.metrics import mean_absolute_error\nmae = mean_absolute_error(y_test, y_pred)\nprint(f'MAE: {mae:.4f}')",
        "visual": "Simple distance markers from each point to the prediction line.",
        "lib": "sklearn"
    },
    "r-squared": {
        "explanation": "R-squared (R²) represents the proportion of variance in the dependent variable that is explained by the model.",
        "code": "from sklearn.metrics import r2_score\nr2 = r2_score(y_test, y_pred)\nprint(f'R-Squared: {r2:.4f}')",
        "visual": "A percentage dial showing the goodness-of-fit from 0 (no fit) to 1 (perfect fit).",
        "lib": "sklearn"
    },
    "bias-variance tradeoff": {
        "explanation": "The Bias-Variance Tradeoff is the balance between a model that is too simple (high bias) and one that is overly sensitive to data (high variance).",
        "code": "from sklearn.linear_model import Ridge\n# Increase alpha to reduce variance (more bias)\nmodel = Ridge(alpha=10.0)\nmodel.fit(X_train, y_train)",
        "visual": "A target showing tight groupings vs. central location — bias is how far from center, variance is how scattered.",
        "lib": "sklearn"
    },
    "error analysis": {
        "explanation": "Error Analysis involves systematically auditing model failures to find patterns, diagnose problems, and improve model performance.",
        "code": "from sklearn.metrics import confusion_matrix, classification_report\ncm = confusion_matrix(y_test, y_pred)\nprint(classification_report(y_test, y_pred))",
        "visual": "A magnifying glass looking at wrong predictions to find systemic patterns.",
        "lib": "sklearn"
    },
    "feature engineering": {
        "explanation": "Feature Engineering is the process of creating new input features from raw data to improve model performance.",
        "code": "import pandas as pd\n# Create new features\ndf['age_squared'] = df['age'] ** 2\ndf['income_log'] = df['income'].apply(lambda x: np.log(x+1))\ndf['age_income'] = df['age'] * df['income']",
        "visual": "Raw ingredients (raw data) being chopped, seasoned, and combined into a gourmet dish (powerful features).",
        "lib": "sklearn"
    },
    "data preprocessing": {
        "explanation": "Data Preprocessing transforms raw data into a clean, usable format for machine learning models through normalization, encoding, and handling missing values.",
        "code": "from sklearn.preprocessing import StandardScaler\nfrom sklearn.impute import SimpleImputer\n# Handle missing values\nimputer = SimpleImputer(strategy='mean')\nX = imputer.fit_transform(X)\n# Normalize\nscaler = StandardScaler()\nX = scaler.fit_transform(X)",
        "visual": "Dirty, messy data going through a filter and coming out clean, organized, and ready for analysis.",
        "lib": "sklearn"
    },
    "hyperparameter tuning": {
        "explanation": "Hyperparameter Tuning finds the optimal configuration settings for a machine learning algorithm to maximize model performance.",
        "code": "from sklearn.model_selection import GridSearchCV\nfrom sklearn.ensemble import RandomForestClassifier\nparam_grid = {'n_estimators': [50, 100, 200], 'max_depth': [None, 5, 10]}\ngrid_search = GridSearchCV(RandomForestClassifier(), param_grid, cv=5)\ngrid_search.fit(X_train, y_train)\nprint(grid_search.best_params_)",
        "visual": "A 3D landscape where you are searching for the lowest valley (best parameters) using a systematic grid.",
        "lib": "sklearn"
    }
}

# ============================================================
# HYBRID AI ENGINE — Generates content for ANY topic
# ============================================================
def generate_explanation(topic):
    if not topic:
        return "Please enter a topic.", "", "", "", ""

    topic_lower = topic.lower().strip()
    topic_title = format_title(topic)

    # Search knowledge base (smart fuzzy match)
    matches = [(k, d) for k, d in ML_KNOWLEDGE_BASE.items()
               if k in topic_lower or topic_lower in k]

    if matches:
        matched_pair = next(((k, d) for k, d in matches if k == topic_lower), None)
        if not matched_pair:
            matched_pair = max(matches, key=lambda x: len(x[0]))

        key_found, data = matched_pair
        lib_note = ""
        if 'lib' in data and not check_library(data['lib']):
            lib_note = f"\n\n[Note: This code requires the '{data['lib']}' library. Install it with: pip install {data['lib']}]"

        final_explanation = data['explanation'] + f"\n\nIn real-world applications, {format_title(key_found)} is essential for building high-performance AI systems." + lib_note
        audio_text = (
            f"[INTRO]\n"
            f"Welcome to LearnSphere — your AI-powered guide to Machine Learning. "
            f"In today's lesson, we're diving deep into {format_title(key_found)}.\n\n"
            f"[CORE EXPLANATION]\n"
            f"{data['explanation']}\n\n"
            f"[KEY TAKEAWAY]\n"
            f"In real-world applications, {format_title(key_found)} is a cornerstone of modern AI systems. "
            f"Mastering this concept will significantly elevate your ability to design and deploy high-performance machine learning models.\n\n"
            f"[CALL TO ACTION]\n"
            f"Continue exploring, experiment with the code examples provided, and remember — every expert was once a beginner. "
            f"Keep learning with LearnSphere."
        )
        return format_title(key_found), final_explanation, data['code'], data['visual'], audio_text

    # FALLBACK: Dynamic AI Generation for any unknown topic
    t = topic_title
    dyn_explanation = f"""{t} is an important and growing concept in modern AI and Machine Learning.

Machine Learning enables systems to learn from data patterns to make intelligent predictions. 
{t} plays a crucial role in optimizing these predictive models and building smarter AI systems.

Key areas where {t} makes an impact:
  • Predictive Analytics — Forecasting future outcomes from historical data
  • Pattern Recognition — Identifying hidden structures in complex datasets
  • Automated Decision Systems — Making data-driven choices at scale
  • Scalable Data Intelligence — Processing massive datasets efficiently

Understanding {t} is essential for building high-performing AI models that solve real-world challenges 
in healthcare, finance, autonomous systems, and beyond."""

    dyn_code = f"""# LearnSphere — Dynamic Implementation for {t}
import numpy as np
from sklearn.model_selection import train_test_split

# Generate sample dataset
X = np.random.rand(200, 5)
y = np.random.randint(0, 2, 200)

# Split into train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training {t} model on {{X_train.shape[0]}} samples...")
print(f"Testing on {{X_test.shape[0]}} samples")
print("Dataset shape:", X.shape)"""

    dyn_visual = f"A dynamic data-flow architecture diagram showing how {t} processes raw inputs through multiple intelligent layers to produce actionable predictions."
    dyn_audio = (
        f"[INTRO]\n"
        f"Welcome to LearnSphere — your AI-powered guide to cutting-edge concepts. "
        f"In today's lesson, we are exploring {t}.\n\n"
        f"[CORE EXPLANATION]\n"
        f"{t} is an important and growing concept in modern AI and Machine Learning. "
        f"It plays a critical role in optimizing predictive models and enabling smarter, data-driven systems. "
        f"Key impact areas include Predictive Analytics, Pattern Recognition, Automated Decision Systems, and Scalable Data Intelligence.\n\n"
        f"[KEY TAKEAWAY]\n"
        f"Understanding {t} is essential for building high-performing AI models that solve real-world challenges "
        f"in healthcare, finance, autonomous systems, and beyond.\n\n"
        f"[CALL TO ACTION]\n"
        f"Continue exploring, experiment with the code examples provided, and remember — every expert was once a beginner. "
        f"Keep learning with LearnSphere."
    )

    return t, dyn_explanation, dyn_code, dyn_visual, dyn_audio


# ============================================================
# VISUAL CONCEPT DIAGRAMS — Inline SVG for every ML topic
# ============================================================
import os, re
from flask import send_file, abort, Response

BG   = "#0f172a"
ACC  = "#6366f1"
ACC2 = "#a855f7"
GRN  = "#22c55e"
YEL  = "#eab308"
RED  = "#ef4444"
CYN  = "#06b6d4"
WHT  = "#f1f5f9"
MUT  = "#94a3b8"

def _svg(content, w=600, h=380):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
            f'style="font-family:Outfit,Arial,sans-serif;background:{BG};">'
            f'<defs><filter id="glow"><feGaussianBlur stdDeviation="3" result="b"/>'
            f'<feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter></defs>'
            f'{content}</svg>')

def _box(x,y,w,h,fill=ACC,rx=10,op=1,stroke="none",sw=0):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" opacity="{op}" stroke="{stroke}" stroke-width="{sw}"/>'

def _txt(x,y,t,size=13,fill=WHT,anchor="middle",bold=False,dy=0):
    fw = "700" if bold else "400"
    return f'<text x="{x}" y="{y}" dy="{dy}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{fw}">{t}</text>'

def _arr(x1,y1,x2,y2,col=ACC,sw=2):
    dx,dy=x2-x1,y2-y1; L=max((dx**2+dy**2)**0.5,1)
    ux,uy=dx/L,dy/L; ax,ay=x2-12*ux,y2-12*uy
    p1x,p1y=ax-6*uy,ay+6*ux; p2x,p2y=ax+6*uy,ay-6*ux
    return (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{col}" stroke-width="{sw}"/>'
            f'<polygon points="{x2},{y2} {p1x},{p1y} {p2x},{p2y}" fill="{col}"/>')

def _circ(cx,cy,r,fill=ACC,op=1,glow=False):
    gf = ' filter="url(#glow)"' if glow else ""
    return f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{fill}" opacity="{op}"{gf}/>'

def _title(t):
    return _box(0,0,600,46,"#1e293b",0)+_txt(300,30,t,17,WHT,bold=True)

# --- individual diagram builders ---
def _diag_machine_learning():
    c=_title("Machine Learning: Data → Model → Predictions")
    c+=_box(30,80,120,60,"#1e3a5f",8)+_txt(90,115,"Raw Data",13,CYN,bold=True)
    c+=_box(240,80,120,60,ACC,8)+_txt(300,105,"ML",14,WHT,bold=True)+_txt(300,123,"Model",13,WHT)
    c+=_box(450,80,120,60,GRN,8)+_txt(510,115,"Predictions",12,WHT,bold=True)
    c+=_arr(150,110,240,110,CYN)+_arr(360,110,450,110,GRN)
    c+=_box(200,200,200,55,"#1e293b",8,stroke=YEL,sw=2)
    c+=_txt(300,225,"Evaluate & Improve",12,YEL,bold=True)+_txt(300,243,"(Feedback Loop)",11,MUT)
    c+=_arr(510,140,510,280,MUT)+_arr(510,280,300,255,YEL)+_arr(300,255,300,140,YEL)
    c+=_txt(300,355,"The model learns from data and improves over time",12,MUT)
    return _svg(c)

def _diag_regression():
    c=_title("Regression: Predicting Continuous Values")
    for i,(x,y) in enumerate([(70,280),(120,240),(170,270),(220,210),(270,190),(320,160),(370,150),(420,130),(470,100),(520,90)]):
        c+=_circ(x,y,6,ACC2)
    c+=f'<line x1="55" y1="300" x2="545" y2="80" stroke="{YEL}" stroke-width="3"/>'
    c+=_txt(300,330,"Best Fit Line (Regression Line)",13,YEL)+_txt(300,350,"Minimizes distance from all data points",12,MUT)
    c+=_txt(55,320,"X",13,WHT)+_txt(40,160,"Y",13,WHT)
    c+=f'<line x1="55" y1="70" x2="55" y2="310" stroke="{MUT}" stroke-width="1.5"/>'
    c+=f'<line x1="55" y1="310" x2="545" y2="310" stroke="{MUT}" stroke-width="1.5"/>'
    return _svg(c)

def _diag_logistic_regression():
    c=_title("Logistic Regression: Sigmoid Curve")
    c+=f'<line x1="55" y1="70" x2="55" y2="330" stroke="{MUT}" stroke-width="1.5"/>'
    c+=f'<line x1="55" y1="200" x2="555" y2="200" stroke="{MUT}" stroke-width="1.5"/>'
    pts=" ".join(f"{55+i*5},{200-140/(1+2.718**((i*5-250)/40)):.1f}" for i in range(100))
    c+=f'<polyline points="{pts}" fill="none" stroke="{ACC}" stroke-width="3"/>'
    c+=_txt(300,355,"S-shaped Sigmoid maps any input → probability 0 to 1",12,MUT)
    c+=_txt(570,80,"P=1",11,GRN,"start")+_txt(570,200,"P=0.5",11,YEL,"start")+_txt(570,325,"P=0",11,RED,"start")
    c+=f'<line x1="55" y1="80" x2="550" y2="80" stroke="{GRN}" stroke-width="1" stroke-dasharray="4,4"/>'
    c+=f'<line x1="55" y1="320" x2="550" y2="320" stroke="{RED}" stroke-width="1" stroke-dasharray="4,4"/>'
    return _svg(c)

def _diag_linear_regression():
    c=_diag_regression().replace("Regression: Predicting Continuous Values","Linear Regression: Straight Line Fit")
    return c

def _diag_decision_tree():
    c=_title("Decision Tree: Split by Feature Values")
    c+=_box(220,60,160,44,ACC,8)+_txt(300,78,"Feature > threshold?",11,WHT,bold=True)+_txt(300,94,"Root Node",10,MUT)
    c+=_arr(300,104,180,155,MUT)+_arr(300,104,420,155,MUT)
    c+=_txt(220,140,"Yes",11,GRN)+_txt(380,140,"No",11,RED)
    c+=_box(110,158,140,44,"#1e3a5f",8)+_txt(180,176,"Split Again",11,WHT,bold=True)+_txt(180,192,"(child node)",10,MUT)
    c+=_box(350,158,140,44,"#1e3a5f",8)+_txt(420,176,"Split Again",11,WHT,bold=True)+_txt(420,192,"(child node)",10,MUT)
    c+=_arr(180,202,120,252,MUT)+_arr(180,202,240,252,MUT)
    c+=_arr(420,202,360,252,MUT)+_arr(420,202,480,252,MUT)
    c+=_box(70,255,100,38,GRN,8)+_txt(120,279,"Class A",12,WHT,bold=True)
    c+=_box(185,255,100,38,RED,8)+_txt(235,279,"Class B",12,WHT,bold=True)
    c+=_box(315,255,100,38,GRN,8)+_txt(365,279,"Class A",12,WHT,bold=True)
    c+=_box(430,255,100,38,RED,8)+_txt(480,279,"Class B",12,WHT,bold=True)
    c+=_txt(300,340,"Leaf nodes hold final class prediction",12,MUT)
    return _svg(c)

def _diag_random_forest():
    c=_title("Random Forest: Ensemble of Decision Trees")
    colors=[ACC,"#7c3aed",CYN,"#0ea5e9"]
    for i,col in enumerate(colors):
        x=40+i*140
        c+=_box(x,65,110,120,col,8,0.85)
        c+=_txt(x+55,82,f"Tree {i+1}",11,WHT,bold=True)
        c+=_txt(x+55,102,"[decision",10,WHT)+_txt(x+55,116,"tree]",10,WHT)
        c+=_arr(x+55,185,300,240,MUT)
        c+=_txt(x+55,210,f"Vote {i+1}",10,YEL)
    c+=_box(195,243,210,48,GRN,10)+_txt(300,263,"Majority Vote",13,WHT,bold=True)+_txt(300,279,"→ Final Prediction",11,WHT)
    c+=_txt(300,345,"More trees = lower variance = better accuracy",12,MUT)
    return _svg(c)

def _diag_svm():
    c=_title("SVM: Maximum Margin Hyperplane")
    for cx,cy in [(120,120),(100,160),(150,140),(130,200),(170,175)]:
        c+=_circ(cx,cy,8,ACC)
    for cx,cy in [(400,200),(430,160),(460,220),(410,250),(450,175)]:
        c+=_circ(cx,cy,8,RED)
    c+=f'<line x1="270" y1="60" x2="270" y2="330" stroke="{WHT}" stroke-width="3"/>'
    c+=f'<line x1="220" y1="60" x2="220" y2="330" stroke="{MUT}" stroke-width="1.5" stroke-dasharray="6,4"/>'
    c+=f'<line x1="320" y1="60" x2="320" y2="330" stroke="{MUT}" stroke-width="1.5" stroke-dasharray="6,4"/>'
    c+=_box(100,60,200,16,"#1e293b",4)+_txt(270,64,"← Margin →",11,YEL)
    c+=_circ(135,145,10,"none",1)+f'<circle cx="135" cy="145" r="10" fill="none" stroke="{YEL}" stroke-width="2"/>'
    c+=_circ(420,195,10,"none",1)+f'<circle cx="420" cy="195" r="10" fill="none" stroke="{YEL}" stroke-width="2"/>'
    c+=_txt(300,355,"Support Vectors define the decision boundary",12,MUT)
    return _svg(c)

def _diag_knn():
    c=_title("KNN: K-Nearest Neighbors Classification")
    c+=_circ(300,190,70,"#1e3a5f",0.5)
    c+=f'<circle cx="300" cy="190" r="70" fill="none" stroke="{ACC}" stroke-width="2" stroke-dasharray="5,4"/>'
    c+=_circ(300,190,14,YEL,1,True)+_txt(300,185,"?",13,BG,bold=True)
    near=[(240,150,ACC),(330,145,ACC),(265,230,RED),(310,230,ACC),(350,200,RED)]
    far=[(150,100,RED),(170,280,ACC),(430,130,RED),(420,260,ACC),(200,210,RED)]
    for cx,cy,col in near:
        c+=_circ(cx,cy,9,col)
        c+=f'<line x1="300" y1="190" x2="{cx}" y2="{cy}" stroke="{MUT}" stroke-width="1" stroke-dasharray="4,3"/>'
    for cx,cy,col in far:
        c+=_circ(cx,cy,9,col)
    c+=_txt(300,345,"Majority class of K nearest neighbors wins",12,MUT)
    c+=_txt(180,355,"■ Blue",11,ACC)+_txt(400,355,"■ Red",11,RED)+_txt(300,370,"★ Query",11,YEL)
    return _svg(c,600,390)

def _diag_naive_bayes():
    c=_title("Naive Bayes: Probabilistic Classification")
    headers=["Feature","P(Spam)","P(Ham)"]
    rows=[("Word: 'Win'","0.87","0.13"),("Word: 'Free'","0.79","0.21"),("Word: 'Hello'","0.12","0.88"),("Word: 'Meeting'","0.05","0.95")]
    for i,h in enumerate(headers):
        c+=_box(60+i*160,70,150,32,ACC,4)+_txt(135+i*160,91,h,12,WHT,bold=True)
    for j,(r0,r1,r2) in enumerate(rows):
        bg="#1e293b" if j%2==0 else "#0f172a"
        c+=_box(60,106+j*36,150,34,bg,0)+_txt(135,129+j*36,r0,11,WHT)
        c+=_box(220,106+j*36,150,34,RED if float(r1)>0.5 else bg,0)+_txt(295,129+j*36,r1,12,RED if float(r1)>0.5 else GRN,bold=True)
        c+=_box(380,106+j*36,150,34,GRN if float(r2)>0.5 else bg,0)+_txt(455,129+j*36,r2,12,GRN if float(r2)>0.5 else RED,bold=True)
    c+=_box(60,255,470,50,GRN,8)+_txt(295,275,"Result: P(Spam | features) > P(Ham)",13,WHT,bold=True)+_txt(295,292,"→ Classified as SPAM",12,WHT)
    c+=_txt(295,345,"Each feature contributes independently to probability",12,MUT)
    return _svg(c)

def _diag_xgboost():
    c=_title("XGBoost: Gradient Boosting Trees")
    for i in range(4):
        x=40+i*140; err="Residual" if i>0 else "Data"
        c+=_box(x,70,110,65,ACC if i==0 else "#1e3a5f",8)
        c+=_txt(x+55,93,f"Tree {i+1}",12,WHT,bold=True)
        c+=_txt(x+55,110,"Trains on",10,MUT)+_txt(x+55,125,err,10,YEL if i>0 else CYN)
        if i<3: c+=_arr(x+110,102,x+140,102,YEL)
        c+=_arr(x+55,135,x+55,175,MUT)
        c+=_box(x,178,110,35,"#1e293b",6,stroke=YEL,sw=1)+_txt(x+55,200,f"Pred {i+1}",11,YEL)
    c+=_box(175,243,250,45,GRN,10)
    c+=_txt(300,261,"Sum of all predictions",13,WHT,bold=True)+_txt(300,277,"= Final Output",12,WHT)
    c+=_arr(95,196,190,243,GRN)+_arr(235,196,240,243,GRN)+_arr(375,196,300,243,GRN)+_arr(515,196,400,243,GRN)
    c+=_txt(300,345,"Each tree corrects the errors of the previous one",12,MUT)
    return _svg(c)

def _diag_gradient_boosting():
    return _diag_xgboost().replace("XGBoost:","Gradient Boosting:")

def _diag_clustering():
    c=_title("Clustering: Grouping Similar Data Points")
    clusters=[(160,160,ACC,[(120,130),(155,105),(140,175),(185,145),(175,115)]),
              (330,200,GRN,[(295,170),(325,145),(360,165),(340,215),(295,230)]),
              (460,140,RED,[(430,115),(465,100),(490,135),(445,165),(480,165)])]
    for cx,cy,col,pts in clusters:
        c+=f'<circle cx="{cx}" cy="{cy}" r="55" fill="{col}" opacity="0.12"/>'
        c+=f'<circle cx="{cx}" cy="{cy}" r="55" fill="none" stroke="{col}" stroke-width="1.5" stroke-dasharray="5,4"/>'
        c+=_circ(cx,cy,8,col,1,True)
        for px,py in pts: c+=_circ(px,py,6,col)
    c+=_txt(160,250,"Cluster 1",12,ACC)+_txt(330,280,"Cluster 2",12,GRN)+_txt(460,220,"Cluster 3",12,RED)
    c+=_txt(300,330,"Unsupervised: no labels needed",13,MUT,bold=True)
    return _svg(c)

def _diag_kmeans():
    c=_title("K-Means Clustering: Centroid-Based Groups")
    clusters=[(150,160,ACC,"★",[(110,130),(150,100),(130,185),(180,145),(170,110)]),
              (330,195,GRN,"★",[(295,165),(325,140),(360,160),(340,215),(285,225)]),
              (470,140,RED,"★",[(435,110),(475,95),(500,130),(450,165),(490,165)])]
    for cx,cy,col,s,pts in clusters:
        c+=f'<circle cx="{cx}" cy="{cy}" r="58" fill="{col}" opacity="0.1"/>'
        c+=f'<circle cx="{cx}" cy="{cy}" r="58" fill="none" stroke="{col}" stroke-width="1.5" stroke-dasharray="5,4"/>'
        c+=_txt(cx,cy+5,s,22,col,"middle",True)
        for px,py in pts:
            c+=_circ(px,py,6,col)
            c+=f'<line x1="{cx}" y1="{cy}" x2="{px}" y2="{py}" stroke="{col}" stroke-width="0.8" opacity="0.4"/>'
    c+=_txt(300,330,"★ = Centroid  |  Dots = Data Points",12,MUT)
    c+=_txt(300,348,"Algorithm moves centroids until stable",12,MUT)
    return _svg(c)

def _diag_dbscan():
    c=_title("DBSCAN: Density-Based Clustering + Noise")
    clusters=[(170,170,ACC,[(130,145),(160,115),(140,195),(200,150),(185,120),(155,170),(175,200)]),
              (420,180,GRN,[(390,155),(420,130),(450,155),(440,200),(400,205),(430,175),(460,185)])]
    noise=[(60,80),(540,290),(80,300),(560,90),(300,320),(310,65)]
    for cx,cy,col,pts in clusters:
        c+=f'<circle cx="{cx}" cy="{cy}" r="68" fill="{col}" opacity="0.12"/>'
        for px,py in pts: c+=_circ(px,py,7,col)
    for nx,ny in noise:
        c+=_circ(nx,ny,6,MUT)+f'<circle cx="{nx}" cy="{ny}" r="6" fill="none" stroke="{MUT}" stroke-width="1.5"/>'
    c+=_txt(170,265,"Dense Cluster 1",11,ACC)+_txt(420,265,"Dense Cluster 2",11,GRN)
    c+=_txt(300,300,"● Gray = Noise / Outlier points",12,MUT)
    c+=_txt(300,320,"DBSCAN finds clusters of any shape",12,MUT)
    return _svg(c)

def _diag_pca():
    c=_title("PCA: Dimensionality Reduction")
    c+=_box(30,65,220,230,"#1e293b",10)
    c+=_txt(140,90,"3D Data Space",12,ACC,bold=True)
    pts3d=[(80,150),(100,120),(130,160),(110,190),(150,140),(170,120),(70,180),(140,200)]
    for px,py in pts3d: c+=_circ(px,py,6,ACC2)
    c+=_arr(265,185,340,185,YEL)
    c+=_txt(302,175,"PCA",11,YEL,bold=True)+_txt(302,195,"Reduce",10,MUT)
    c+=_box(355,65,220,230,"#1e293b",10)
    c+=_txt(465,90,"2D Principal Components",12,GRN,bold=True)
    c+=f'<line x1="365" y1="180" x2="565" y2="180" stroke="{MUT}" stroke-width="1.5"/>'
    c+=f'<line x1="465" y1="80" x2="465" y2="280" stroke="{MUT}" stroke-width="1.5"/>'
    c+=_txt(465,295,"PC1",11,GRN)+_txt(375,180,"PC2",11,GRN)
    pts2d=[(390,165),(410,155),(435,170),(420,190),(450,158),(470,145),(395,185),(445,200)]
    for px,py in pts2d: c+=_circ(px,py,6,GRN)
    c+=_txt(300,348,"Keeps maximum variance in fewer dimensions",12,MUT)
    return _svg(c)

def _diag_svd():
    c=_title("SVD: Matrix Decomposition")
    c+=_box(30,80,140,140,"#1e3a5f",8)+_txt(100,145,"Matrix A",14,ACC,bold=True)+_txt(100,165,"(m × n)",11,MUT)
    c+=_txt(190,155,"=",22,WHT)
    c+=_box(215,105,80,90,"#1e293b",8,stroke=GRN,sw=2)+_txt(255,145,"U",18,GRN,bold=True)+_txt(255,162,"(m×r)",10,MUT)
    c+=_txt(305,155,"×",16,WHT)
    c+=_box(325,105,80,90,"#1e293b",8,stroke=YEL,sw=2)+_txt(365,145,"Σ",18,YEL,bold=True)+_txt(365,162,"(r×r)",10,MUT)
    c+=_txt(415,155,"×",16,WHT)
    c+=_box(425,105,80,90,"#1e293b",8,stroke=ACC2,sw=2)+_txt(465,145,"Vᵀ",18,ACC2,bold=True)+_txt(465,162,"(r×n)",10,MUT)
    c+=_box(30,245,510,60,"#0f172a",8,stroke=MUT,sw=1)
    c+=_txt(286,270,"Use top-K singular values to compress data",13,WHT,bold=True)
    c+=_txt(286,290,"→ Recommendation systems, image compression",12,MUT)
    c+=_txt(286,348,"Decomposes any matrix into 3 simpler matrices",12,MUT)
    return _svg(c)

def _diag_neural_networks():
    c=_title("Neural Network: Input → Hidden → Output")
    layers=[(80,[190,230,270]),(240,[170,210,250,290]),(400,[170,210,250,290]),(530,[200,260])]
    lcols=[CYN,ACC,ACC2,GRN]; lbls=["Input","Hidden 1","Hidden 2","Output"]
    for li,(lx,nodes) in enumerate(layers):
        for ni,ny in enumerate(nodes):
            if li<len(layers)-1:
                for ny2 in layers[li+1][1]:
                    c+=f'<line x1="{lx}" y1="{ny}" x2="{layers[li+1][0]}" y2="{ny2}" stroke="{MUT}" stroke-width="0.8" opacity="0.5"/>'
    for li,(lx,nodes) in enumerate(layers):
        for ni,ny in enumerate(nodes):
            c+=_circ(lx,ny,14,lcols[li],1,True)
        c+=_txt(lx,340,lbls[li],11,lcols[li],bold=True)
    c+=_txt(300,360,"Information flows left → right through layers",12,MUT)
    return _svg(c)

def _diag_deep_learning():
    c=_title("Deep Learning: Many Hidden Layers")
    cols=[CYN,ACC,"#7c3aed",ACC2,"#db2777",GRN]
    lbls=["Input","Layer 1","Layer 2","Layer 3","Layer 4","Output"]
    xs=[55,145,235,340,435,540]; nodes=[3,5,6,6,5,2]
    for li in range(len(xs)-1):
        ny_list1=[100+j*40 for j in range(nodes[li])]
        ny_list2=[100+j*40 for j in range(nodes[li+1])]
        for y1 in ny_list1:
            for y2 in ny_list2:
                c+=f'<line x1="{xs[li]}" y1="{y1}" x2="{xs[li+1]}" y2="{y2}" stroke="{MUT}" stroke-width="0.6" opacity="0.4"/>'
    for li,(lx,nc) in enumerate(zip(xs,nodes)):
        start_y=100; col=cols[li]
        for j in range(nc): c+=_circ(lx,start_y+j*40,11,col,1)
        c+=_txt(lx,320,lbls[li],9,col,bold=True)
    c+=_txt(300,350,"Deeper = learns more complex patterns",12,MUT)
    return _svg(c)

def _diag_cnn():
    c=_title("CNN: Image → Convolution → Prediction")
    c+=_box(20,80,80,160,"#1e3a5f",6)+_txt(60,165,"Input\nImage",12,CYN)
    for i in range(3):
        c+=_box(22+i*26,82+i*26,30,30,CYN,2,0.3+i*0.2)
    c+=_arr(102,160,130,160,MUT)
    c+=_box(130,90,90,140,"#2d1b69",6)+_txt(175,155,"Conv2D\nFilters",12,ACC2)
    for i in range(4): c+=f'<rect x="{133+i*20}" y="{93+i*8}" width="16" height="16" rx="2" fill="{ACC2}" opacity="{0.3+i*0.15}"/>'
    c+=_arr(222,160,255,160,MUT)
    c+=_box(255,105,70,110,"#1e293b",6,stroke=YEL,sw=1)+_txt(290,158,"Pooling",12,YEL)
    c+=_arr(327,160,360,160,MUT)
    c+=_box(360,100,90,130,ACC,6)+_txt(405,160,"Dense\nLayers",12,WHT)
    c+=_arr(452,160,490,160,MUT)
    c+=_box(490,120,90,80,GRN,8)+_txt(535,158,"Class\nOutput",12,WHT,bold=True)
    c+=_txt(300,350,"Convolution filters detect edges → shapes → objects",12,MUT)
    return _svg(c)

def _diag_rnn():
    c=_title("RNN: Sequential Memory Network")
    for i,t in enumerate(["t−2","t−1","t","t+1"]):
        x=60+i*130
        c+=_box(x,90,100,80,ACC,10)
        c+=_txt(x+50,125,"RNN Cell",12,WHT,bold=True)+_txt(x+50,142,t,11,MUT)
        c+=_txt(x+50,75,f"x_{t}",12,CYN)+_arr(x+50,80,x+50,90,CYN,1.5)
        c+=_txt(x+50,195,f"h_{t}",12,GRN)+_arr(x+50,170,x+50,195,GRN,1.5)
        if i<3: c+=_arr(x+100,130,x+130,130,YEL)
    c+=_txt(300,230,"Hidden state h carries memory to next step",12,MUT)
    c+=f'<path d="M 540 130 Q 600 130 600 240 Q 600 280 60 280 Q 0 280 0 130 Q 0 80 60 80" fill="none" stroke="{YEL}" stroke-width="1.5" stroke-dasharray="6,4"/>'
    c+=_txt(300,345,"Recurrent loop = memory of previous inputs",12,MUT)
    return _svg(c)

def _diag_lstm():
    c=_title("LSTM: Long Short-Term Memory Gates")
    gcolors=[RED,GRN,ACC2,ACC]; gnames=["Forget\nGate","Input\nGate","Cell\nUpdate","Output\nGate"]
    for i,(col,name) in enumerate(zip(gcolors,gnames)):
        x=50+i*130
        c+=_box(x,90,110,60,col,8,0.85)
        lines=name.split("\n")
        c+=_txt(x+55,116,lines[0],12,WHT,bold=True)+_txt(x+55,131,lines[1],12,WHT)
    c+=f'<line x1="30" y1="65" x2="570" y2="65" stroke="{YEL}" stroke-width="3"/>'
    c+=_txt(300,55,"Cell State (Memory) ─────────────────────────────────►",12,YEL)
    for i in range(4):
        x=50+i*130
        c+=_arr(x+55,88,x+55,68,MUT)
        c+=_arr(x+55,150,x+55,185,MUT)
    c+=_txt(300,205,"h(t−1)",12,CYN)+_txt(300,225,"← Previous hidden state flows in",11,MUT)
    c+=_txt(300,310,"Gates learn WHAT to remember and forget",12,MUT,bold=False)
    c+=_txt(300,328,"Solves vanishing gradient in long sequences",12,MUT)
    return _svg(c)

def _diag_gan():
    c=_title("GAN: Generator vs Discriminator")
    c+=_box(30,80,160,80,ACC,8)+_txt(110,110,"Generator",14,WHT,bold=True)+_txt(110,130,"Creates fake data",11,MUT)
    c+=_arr(190,120,240,190,YEL)
    c+=_box(230,155,140,80,"#1e293b",8,stroke=YEL,sw=2)+_txt(300,185,"Fake",13,YEL,bold=True)+_txt(300,203,"Samples",12,YEL)
    c+=_box(30,220,160,80,GRN,8)+_txt(110,250,"Real Data",14,WHT,bold=True)+_txt(110,270,"Training set",11,MUT)
    c+=_arr(190,260,240,235,GRN)
    c+=_arr(370,195,410,195,MUT)
    c+=_box(410,155,160,80,RED,8)+_txt(490,185,"Discriminator",13,WHT,bold=True)+_txt(490,203,"Real or Fake?",11,MUT)
    c+=_arr(490,235,490,300,MUT)
    c+=_box(390,300,200,44,ACC2,8)+_txt(490,317,"Loss signal",13,WHT)+_txt(490,333,"→ both improve",11,MUT)
    c+=_arr(490,344,110,344,ACC2)+_arr(110,344,110,300,ACC2)
    c+=_txt(300,370,"Minimax game: Generator improves, Discriminator improves",11,MUT)
    return _svg(c,600,390)

def _diag_transformer():
    c=_title("Transformer: Self-Attention Architecture")
    words=["The","cat","sat","on","mat"]
    for i,w in enumerate(words):
        x=55+i*100
        c+=_box(x,280,80,36,ACC,6)+_txt(x+40,303,w,12,WHT,bold=True)
    for i in range(5):
        for j in range(5):
            if i!=j:
                x1=95+i*100; x2=95+j*100
                op=0.15 if abs(i-j)>2 else 0.4
                c+=f'<line x1="{x1}" y1="280" x2="{x2}" y2="280" stroke="{ACC}" stroke-width="{1+op*2}" opacity="{op}"/>'
    c+=_box(170,80,260,80,"#1e293b",8,stroke=ACC2,sw=2)
    c+=_txt(300,108,"Multi-Head Attention",13,ACC2,bold=True)
    c+=_txt(300,126,"+ Feed Forward Network",12,WHT)
    for i in range(5):
        c+=_arr(95+i*100,280,95+i*100,248,MUT,1)
        c+=_arr(95+i*100,165,95+i*100,140,GRN,1)
    c+=_txt(300,245,"Self-Attention: every word attends to all others",12,MUT)
    c+=_txt(300,358,"Processes entire sequence in parallel",12,MUT)
    return _svg(c)

def _diag_bert():
    c=_title("BERT: Bidirectional Encoder Representations")
    words=["I","love","[MASK]","learning"]
    for i,w in enumerate(words):
        x=65+i*120
        col=YEL if w=="[MASK]" else ACC
        c+=_box(x,240,100,40,col,6)+_txt(x+50,265,w,12,WHT,bold=True)
        c+=_arr(x+50,238,x+50,200,MUT,1.5)
        c+=_box(x,150,100,46,ACC2,6)
        c+=_txt(x+50,168,"BERT",12,WHT,bold=True)+_txt(x+50,184,"Encoder",11,MUT)
    c+=_box(295,80,120,46,GRN,8)+_txt(355,100,"ML",16,WHT,bold=True)+_txt(355,117,"← Predicted",11,WHT)
    c+=_arr(355,150,355,126,GRN)
    for i in range(4):
        for j in range(4):
            if i!=j:
                x1=115+i*120; x2=115+j*120
                c+=f'<line x1="{x1}" y1="173" x2="{x2}" y2="173" stroke="{MUT}" stroke-width="0.8" opacity="0.35"/>'
    c+=_txt(300,305,"Looks LEFT and RIGHT simultaneously",13,YEL,bold=True)
    c+=_txt(300,325,"Pre-trained on masked language modeling",12,MUT)
    return _svg(c)

def _diag_nlp():
    c=_title("NLP: Text → Numbers → Intelligence")
    c+=_box(20,80,140,55,"#1e293b",6)+_txt(90,102,"Raw Text",12,WHT,bold=True)+_txt(90,118,'"I love ML!"',11,MUT)
    c+=_arr(162,107,200,107,YEL)
    c+=_box(200,80,120,55,ACC,6)+_txt(260,102,"Tokenize",12,WHT,bold=True)+_txt(260,118,"['I','love','ML']",9,MUT)
    c+=_arr(322,107,360,107,YEL)
    c+=_box(360,80,110,55,"#7c3aed",6)+_txt(415,102,"Vectorize",12,WHT,bold=True)+_txt(415,118,"TF-IDF/Word2Vec",9,MUT)
    c+=_arr(472,107,510,107,YEL)
    c+=_box(510,80,75,55,GRN,6)+_txt(547,102,"Model",12,WHT,bold=True)+_txt(547,118,"Output",11,MUT)
    c+=_box(30,170,540,100,"#1e293b",8)
    c+=_txt(300,193,"Applications",14,ACC2,bold=True)
    apps=["Sentiment\nAnalysis","Machine\nTranslation","Named Entity\nRecognition","Text\nSummarization","Question\nAnswering"]
    for i,a in enumerate(apps):
        x=60+i*108; lines=a.split("\n")
        c+=_box(x,205,95,50,ACC,6,0.7)
        c+=_txt(x+47,225,lines[0],10,WHT,bold=True)+_txt(x+47,239,lines[1],10,WHT)
    c+=_txt(300,345,"NLP bridges human language and machine understanding",12,MUT)
    return _svg(c)

def _diag_computer_vision():
    c=_title("Computer Vision: Seeing with AI")
    c+=_box(30,80,120,120,"#1e3a5f",8)+_txt(90,95,"Input",12,CYN,bold=True)
    for row in range(4):
        for col in range(4):
            shade=["#3730a3","#4338ca","#4f46e5","#1e3a5f"][row%4]
            c+=_box(35+col*28,105+row*24,24,20,shade,2,0.6+0.1*(row+col)%3)
    c+=_arr(152,140,200,140,MUT)
    tasks=[("200","Object\nDetection",GRN,["Cat: 97%","Dog: 2%"]),(360,"Image\nClassify",ACC2,["Tabby","Feline"])]
    c+=_box(200,90,130,100,GRN,8)+_txt(265,125,"Object\nDetection",13,WHT,bold=True)
    c+=_box(200,90+4,110,30,"none",4,stroke=YEL,sw=2)
    c+=_txt(265,175,"Cat: 97%",11,YEL)
    c+=_arr(332,140,380,140,MUT)
    c+=_box(380,90,130,100,ACC2,8)+_txt(445,120,"Image\nSegment",13,WHT,bold=True)
    for i in range(3):
        c+=_box(385,125+i*20,120,18,["#1e3a5f","#7c3aed","#0f172a"][i],4,0.8)
    c+=_arr(512,140,545,140,MUT)
    c+=_box(545,105,50,70,YEL,8)+_txt(570,135,"Decision",10,BG,bold=True)+_txt(570,152,"Output",10,BG)
    c+=_txt(300,330,"From pixels to understanding",13,MUT,bold=True)
    return _svg(c)

def _diag_reinforcement_learning():
    c=_title("Reinforcement Learning: Agent & Environment")
    c+=_box(40,130,160,80,ACC,10)+_txt(120,163,"AGENT",15,WHT,bold=True)+_txt(120,182,"(learns policy)",11,MUT)
    c+=_box(400,130,160,80,"#1e3a5f",10)+_txt(480,163,"ENVIRONMENT",13,WHT,bold=True)+_txt(480,182,"(world / game)",11,MUT)
    c+=_arr(200,155,400,155,GRN)+_txt(300,146,"Action",12,GRN,bold=True)
    c+=_arr(400,185,200,185,YEL)+_txt(300,200,"State + Reward",12,YEL,bold=True)
    c+=_box(190,250,220,45,GRN,8)+_txt(300,267,"+1 Reward",13,GRN,bold=True)+_txt(300,283,"(goal reached)",11,MUT)
    c+=_box(190,305,220,45,RED,8)+_txt(300,322,"−1 Penalty",13,RED,bold=True)+_txt(300,338,"(wrong move)",11,MUT)
    c+=_txt(300,368,"Goal: maximize cumulative reward over time",12,MUT)
    return _svg(c,600,390)

def _diag_time_series():
    c=_title("Time Series: Forecasting Future Trends")
    c+=f'<line x1="40" y1="300" x2="560" y2="300" stroke="{MUT}" stroke-width="1.5"/>'
    c+=f'<line x1="40" y1="60" x2="40" y2="300" stroke="{MUT}" stroke-width="1.5"/>'
    pts=[(40,240),(80,200),(120,220),(160,170),(200,190),(240,150),(280,160),(320,130),(360,145),(400,110)]
    for i in range(len(pts)-1):
        c+=f'<line x1="{pts[i][0]}" y1="{pts[i][1]}" x2="{pts[i+1][0]}" y2="{pts[i+1][1]}" stroke="{ACC}" stroke-width="2.5"/>'
    forecast=[(400,110),(430,95),(460,80),(490,70),(520,58),(550,48)]
    for i in range(len(forecast)-1):
        c+=f'<line x1="{forecast[i][0]}" y1="{forecast[i][1]}" x2="{forecast[i+1][0]}" y2="{forecast[i+1][1]}" stroke="{YEL}" stroke-width="2.5" stroke-dasharray="8,5"/>'
    c+=f'<line x1="400" y1="60" x2="400" y2="300" stroke="{MUT}" stroke-width="1" stroke-dasharray="4,4"/>'
    c+=_txt(220,320,"Historical Data",12,ACC)+_txt(480,320,"Forecast",12,YEL)
    c+=_txt(400,346,"│",14,MUT)+_txt(300,360,"Past  ←────────  Now ────────→  Future",12,MUT)
    return _svg(c)

def _diag_overfitting():
    c=_title("Overfitting vs Good Fit")
    c+=_box(20,60,260,250,"#1e293b",8)+_txt(150,82,"Overfitting",14,RED,bold=True)
    pts=[(40,220),(65,185),(90,195),(115,165),(140,175),(165,145),(190,160),(215,140),(240,150),(265,125),(265,220)]
    c+=f'<polyline points="{" ".join(f"{x},{y}" for x,y in pts[:-1])}" fill="none" stroke="{RED}" stroke-width="2.5"/>'
    for px,py in pts[:-1]: c+=_circ(px,py,4,WHT)
    c+=_txt(150,295,"Memorizes training noise",11,RED)
    c+=_box(310,60,260,250,"#1e293b",8)+_txt(440,82,"Good Fit",14,GRN,bold=True)
    for px,py in [(330,220),(365,185),(400,195),(435,165),(470,175),(505,145),(540,135)]:
        c+=_circ(px,py,4,WHT)
    c+=f'<line x1="328" y1="230" x2="548" y2="120" stroke="{GRN}" stroke-width="2.5"/>'
    c+=_txt(440,295,"Generalizes to new data",11,GRN)
    c+=_txt(300,345,"High training accuracy + low test accuracy = overfitting",12,MUT)
    return _svg(c)

def _diag_cross_validation():
    c=_title("Cross-Validation: K-Fold Evaluation")
    folds=5; colors=[GRN,GRN,GRN,GRN,GRN]
    for fold in range(folds):
        y=75+fold*47
        for seg in range(folds):
            col=RED if seg==fold else ACC
            c+=_box(60+seg*96,y,90,35,col,4,0.85)
            lbl="TEST" if seg==fold else "Train"
            c+=_txt(60+seg*96+45,y+22,lbl,11,WHT,bold=(seg==fold))
        c+=_txt(32,y+22,f"Fold {fold+1}",11,MUT,"end")
    c+=_box(60,317,480,35,GRN,6)+_txt(300,330,"Average score across all folds = reliable estimate",12,WHT,bold=True)
    c+=_txt(300,367,"Each fold takes a turn as the test set",12,MUT)
    return _svg(c,600,390)

def _diag_accuracy():
    c=_title("Accuracy: Correct / Total Predictions")
    c+=_box(30,70,250,230,"#1e293b",8)+_txt(155,92,"Predicted",14,WHT,bold=True)
    c+=_box(30,70,130,45,ACC,8)+_txt(95,97,"Predicted +",11,WHT,bold=True)
    c+=_box(160,70,120,45,ACC,8)+_txt(220,97,"Predicted −",11,WHT,bold=True)
    c+=_txt(155,135,"True +",11,MUT)+_txt(155,160,"TP = 40",15,GRN,bold=True)
    c+=_txt(215,135,"True +",11,MUT)+_txt(215,160,"FN = 10",15,RED,bold=True)
    c+=_txt(155,230,"True −",11,MUT)+_txt(155,255,"FP = 5",15,YEL,bold=True)
    c+=_txt(215,230,"True −",11,MUT)+_txt(215,255,"TN = 45",15,GRN,bold=True)
    c+=_box(310,70,260,230,"#1e293b",8)
    c+=_txt(440,100,"Accuracy",15,WHT,bold=True)
    c+=_txt(440,135,"= (TP + TN)",13,WHT)+_txt(440,155,"─────────────",13,MUT)+_txt(440,175,"(TP+TN+FP+FN)",13,WHT)
    c+=_txt(440,210,"= (40+45) / 100",13,CYN)
    c+=_txt(440,245,"= 85%",20,GRN,bold=True)
    c+=_txt(300,330,"Confusion Matrix → Accuracy Calculation",12,MUT)
    return _svg(c)

def _diag_generic(topic_title):
    c=_title(f"{topic_title}: Concept Overview")
    icons=["📊","🔬","⚡","🎯","🧠","📈","🔄","💡"]
    areas=["Data Input","Processing","Training","Evaluation","Prediction","Optimization","Iteration","Output"]
    for i,(ic,area) in enumerate(zip(icons,areas)):
        col=[ACC,ACC2,GRN,YEL,CYN,RED,"#f97316","#84cc16"][i]
        x=50+(i%4)*130; y=80+(i//4)*120
        c+=_box(x,y,110,90,col,10,0.15)+_box(x,y,110,90,"none",10,stroke=col,sw=1.5)
        c+=_txt(x+55,y+30,ic,22)+_txt(x+55,y+58,area,11,col,bold=True)
    c+=_txt(300,340,f"{topic_title} — AI & Machine Learning Concept",12,MUT)
    return _svg(c)

# Map every topic to its SVG generator
TOPIC_DIAGRAM_FNS = {
    "machine learning":       _diag_machine_learning,
    "regression":             _diag_regression,
    "logistic regression":    _diag_logistic_regression,
    "linear regression":      _diag_linear_regression,
    "lasso":                  _diag_regression,
    "ridge":                  _diag_regression,
    "polynomial":             _diag_regression,
    "classification":         _diag_decision_tree,
    "decision tree":          _diag_decision_tree,
    "random forest":          _diag_random_forest,
    "svm":                    _diag_svm,
    "knn":                    _diag_knn,
    "naive bayes":            _diag_naive_bayes,
    "xgboost":                _diag_xgboost,
    "gradient boosting":      _diag_gradient_boosting,
    "lightgbm":               _diag_xgboost,
    "catboost":               _diag_xgboost,
    "adaboost":               _diag_xgboost,
    "clustering":             _diag_clustering,
    "k-means":                _diag_kmeans,
    "dbscan":                 _diag_dbscan,
    "pca":                    _diag_pca,
    "svd":                    _diag_svd,
    "neural networks":        _diag_neural_networks,
    "deep learning":          _diag_deep_learning,
    "cnn":                    _diag_cnn,
    "rnn":                    _diag_rnn,
    "lstm":                   _diag_lstm,
    "gan":                    _diag_gan,
    "transformer":            _diag_transformer,
    "bert":                   _diag_bert,
    "nlp":                    _diag_nlp,
    "computer vision":        _diag_computer_vision,
    "reinforcement learning": _diag_reinforcement_learning,
    "time series":            _diag_time_series,
    "overfitting":            _diag_overfitting,
    "cross validation":       _diag_cross_validation,
    "accuracy":               _diag_accuracy,
    "precision":              _diag_accuracy,
    "recall":                 _diag_accuracy,
    "f1-score":               _diag_accuracy,
    "mse":                    _diag_regression,
    "rmse":                   _diag_regression,
    "mae":                    _diag_regression,
    "r-squared":              _diag_regression,
    "bias-variance tradeoff": _diag_overfitting,
    "error analysis":         _diag_accuracy,
    "feature engineering":    _diag_generic,
    "data preprocessing":     _diag_generic,
    "hyperparameter tuning":  _diag_generic,
}

# ============================================================
# FLASK ROUTES
# ============================================================
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/diagram/<path:topic_key>")
def topic_diagram(topic_key):
    """Generate and serve an inline SVG diagram for any topic."""
    fn = TOPIC_DIAGRAM_FNS.get(topic_key)
    if fn:
        try:
            import inspect
            # some functions take topic_title, some take none
            sig = inspect.signature(fn)
            svg = fn(format_title(topic_key)) if sig.parameters else fn()
        except Exception:
            svg = _diag_generic(format_title(topic_key))
    else:
        svg = _diag_generic(format_title(topic_key))
    return Response(svg, mimetype="image/svg+xml")

@app.route("/learn", methods=["POST"])
def learn():
    topic = request.form.get("topic", "").strip()
    mode  = request.form.get("mode", "explanation")

    display_topic, explanation, code, visual_desc, audio_text = generate_explanation(topic)

    # Always use inline SVG diagram for the visual
    topic_key = topic.lower().strip()
    image = f"/diagram/{topic_key}"

    return render_template(
        "result.html",
        topic=display_topic,
        explanation=explanation,
        code=code,
        visual_desc=visual_desc,
        audio_text=audio_text,
        image=image,
        mode=mode
    )


# ============================================================
# STARTUP
# ============================================================
if __name__ == "__main__":
    print("\n" + "=" * 55)
    print("        LEARNSPHERE AI PLATFORM — ACTIVATED")
    print(f"        Version: {VERSION}")
    print("=" * 55)
    print("  Status : Hybrid Intelligence Engine Ready")
    print("  Topics : 50+ Expert Topics + AI Generator")
    print("  URL    : http://127.0.0.1:5000")
    print("=" * 55 + "\n")
    app.run(debug=True)
