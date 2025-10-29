#!/usr/bin/env python
# coding: utf-8

# In[34]:


import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

import plotly.express as px
from prettytable import PrettyTable
from sklearn.model_selection import train_test_split

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import SGDClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import confusion_matrix
from sklearn.metrics import roc_auc_score, auc, roc_curve
from sklearn import model_selection
from sklearn.naive_bayes import BernoulliNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


from sklearn.metrics import classification_report
from scikitplot.metrics import plot_confusion_matrix
import warnings
warnings.filterwarnings("ignore")


# In[3]:


df = pd.read_csv("preprocessed1.csv")
df = df.sample(frac = 1)
df.shape


# In[4]:


df = df.head(10000)


# In[5]:


df.shape


# In[6]:


X = df['Cleaned_text']
y = df['Target']


# In[7]:


x_training, x_test, y_training, y_test= train_test_split(X, y, test_size=0.25)
x_train, x_cv, y_train, y_cv = train_test_split(x_training, y_training, test_size=0.3)


# In[8]:


print("The shape of the training data is:", x_train.shape, y_train.shape)
print("The shape of the CV data is:", x_cv.shape, y_cv.shape)
print("The shape of the test data is:", x_test.shape, y_test.shape)


# ## 4. Vectorization

# ### BOW vectorizer

# In[9]:


count_vect = CountVectorizer(ngram_range=(1,2))
count_vect.fit(x_train)

x_train_bow = count_vect.transform(x_train)
x_cv_bow = count_vect.transform(x_cv)
x_test_bow = count_vect.transform(x_test)


# In[10]:


print("The shape of the training data is:", x_train_bow.shape, y_train.shape)
print("The shape of the CV data is:", x_cv_bow.shape, y_cv.shape)
print("The shape of the test data is:", x_test_bow.shape, y_test.shape)


# ### Tfidf vectorizer

# In[11]:


tfidf_vect = TfidfVectorizer(stop_words=None, ngram_range=(1,2))
tfidf_vect.fit(x_train)

x_train_tfidf = tfidf_vect.transform(x_train)
x_cv_tfidf = tfidf_vect.transform(x_cv)
x_test_tfidf = tfidf_vect.transform(x_test)


# In[12]:


print("The shape of the training data is:", x_train_tfidf.shape, y_train.shape)
print("The shape of the CV data is:", x_cv_tfidf.shape, y_cv.shape)
print("The shape of the test data is:", x_test_tfidf.shape, y_test.shape)


# ## 5. Evaluation

# ## Naive Bayes Classifier

# In[13]:


def nb_train(x_train, x_cv, y_train, y_cv, alg):
    alpha = [10,5,1,0.5,0.1,0.05,0.01,0.005,0.001,0.0005,0.0001,0.00005,0.00001,0.000005,0.000001]
    accuracy_cv = []

    for i in alpha[0:]:
        if (alg == 'Multinomial'):
            nb = MultinomialNB(alpha=i)
        elif (alg == 'Bernoulli'):
            nb = BernoulliNB(alpha=i)
        nb.fit(x_train, y_train)
        prediction = nb.predict(x_cv)
        acc_cv = accuracy_score(y_cv, prediction)
        accuracy_cv.append(acc_cv)
    opt_alpha = alpha[accuracy_cv.index(max(accuracy_cv))]
    x = pd.DataFrame()
    x['Alpha'] = alpha
    x['Accuracy'] = accuracy_cv
    print(x)
            
    plt.plot(alpha, accuracy_cv, 'b-', label="Cross Validation Data")
    plt.legend(loc='lower right')
    plt.title("alpha vs Auc Score")
    plt.ylabel('Auc Score')
    plt.xlabel('alpha')
    plt.show()
    return opt_alpha


# In[14]:


def nb_test(x_train, y_train, x_test, y_test, optimal_alpha, alg):
    if (alg == 'Multinomial'):
        nb = MultinomialNB(alpha=optimal_alpha)
    elif (alg == 'Bernoulli'):
        nb = BernoulliNB(alpha=optimal_alpha)
    nb.fit(x_train, y_train)
    
    prediction = nb.predict(x_test)

    print("The accuracy of the model is:", accuracy_score(y_test, prediction)*100)
    plot_confusion_matrix(y_test, prediction)
    plt.show()
    return accuracy_score(y_test, prediction)*100


# In[15]:


a1 = nb_train(x_train_bow, x_cv_bow, y_train, y_cv, alg='Multinomial')


# In[16]:


b1 = nb_test(x_train_bow, y_train, x_test_bow, y_test, optimal_alpha=a1, alg='Multinomial')


# In[17]:


a2 = nb_train(x_train_bow, x_cv_bow, y_train, y_cv, alg='Bernoulli')
     


# In[18]:


b2 = nb_test(x_train_bow, y_train, x_test_bow, y_test, optimal_alpha=a2, alg='Bernoulli')


# In[19]:


a3 = nb_train(x_train_tfidf, x_cv_tfidf, y_train, y_cv, alg='Multinomial')


# In[20]:


b3 = nb_test(x_train_tfidf, y_train, x_test_tfidf, y_test, optimal_alpha=a3, alg='Multinomial')


# In[21]:


a4 = nb_train(x_train_tfidf, x_cv_tfidf, y_train, y_cv, alg='Bernoulli')


# In[22]:


b4 = nb_test(x_train_tfidf, y_train, x_test_tfidf, y_test, optimal_alpha=a4, alg='Bernoulli')


# In[23]:


t = PrettyTable()
t.field_names = ["Model", "Hyperparameter", "Accuracy"]
t.add_row(["Multinomial Naive bayes using BOW", a1, b1])
t.add_row(["Multinomial Naive bayes using Tf-idf", a3, b3])
t.add_row(["Bernoulli Naive bayes using BOW", a2, b2])
t.add_row(["Bernoulli Naive bayes using Tf-idf", a4, b4])
print(t)
     


# ## Support Vector Machine

# In[24]:


def svm_train(x_train, x_cv, y_train, y_cv, algo):
    alpha = [10**x for x in range(-5, 4)]     
    accuracy_cv = []

    for i in alpha[0:]:
        if (algo == 'Linear'):
            model=SGDClassifier(alpha=i)
            svm = CalibratedClassifierCV(base_estimator=model)
        elif (algo == 'RBF'):
            svm = SVC(C=i, kernel = 'rbf', random_state=0)
        svm.fit(x_train, y_train)
        prediction = svm.predict(x_cv)
        acc_cv = accuracy_score(y_cv, prediction)
        accuracy_cv.append(acc_cv)
    opt_alpha = alpha[accuracy_cv.index(max(accuracy_cv))]
    x = pd.DataFrame()
    x['Alpha'] = alpha
    x['Accuracy'] = accuracy_cv
    print(x)
        
    plt.plot(alpha, accuracy_cv, 'b-', label="Cross Validation Data")
    plt.legend(loc='lower right')
    plt.title("alpha v/s Auc Score")
    plt.ylabel('Auc Score')
    plt.xlabel('alpha ')
    plt.show()
    return opt_alpha


# In[25]:


def svm_test(x_train, y_train, x_test, y_test, optimal_alpha, algo):
    if (algo == 'Linear'):
        model=SGDClassifier(alpha=optimal_alpha)          
        svm = CalibratedClassifierCV(base_estimator=model)
    elif (algo == 'RBF'):
        svm = SVC(C=optimal_alpha, kernel = 'rbf', random_state=0)     
    svm.fit(x_train, y_train)
    prediction = svm.predict(x_test)
    print("The accuracy of the model is:", accuracy_score(y_test, prediction)*100)
    
    plot_confusion_matrix(y_test, prediction)
    plt.show()

    return accuracy_score(y_test, prediction)*100


# In[26]:


a1 = svm_train(x_train_bow, x_cv_bow, y_train, y_cv, algo='Linear')


# In[27]:


b1 = svm_test(x_train_bow, y_train, x_test_bow, y_test, optimal_alpha=a1, algo='Linear')


# In[28]:


a2 = svm_train(x_train_tfidf, x_cv_tfidf, y_train, y_cv, algo='Linear')


# In[29]:


b2 = svm_test(x_train_tfidf, y_train, x_test_tfidf, y_test, optimal_alpha=a2, algo='Linear')


# In[30]:


t = PrettyTable()
t.field_names = ["Model", "Hyperparameter", "Accuracy"]
t.add_row(["Linear SVM using BOW", a1, b1])
t.add_row([" Linear SVM using TF-idf", a2, b2])
print(t)


# ## Logistic Regression

# In[31]:


def logistic_train(x_train, x_cv, y_train, y_cv, penal):
    C = [10000,5000,1000,500,100,50,10,5,1,0.5,0.1,0.05,0.01,0.005,0.001]
    accuracy_cv = []

    for i in C[0:]:
        logistic = LogisticRegression(penalty=penal, C=i)
        logistic.fit(x_train, y_train)
        prediction = logistic.predict(x_cv) 
        acc_cv = accuracy_score(y_cv, prediction)
        accuracy_cv.append(acc_cv)
    opt_C = C[accuracy_cv.index(max(accuracy_cv))]
    x = pd.DataFrame()
    x['Lambda'] = C
    x['Accuracy'] = accuracy_cv
    print(x)
    plt.plot(C, accuracy_cv, 'b-', label="Cross Validation Data")
    plt.legend(loc='lower right')
    plt.title("lamba v/s Auc Score")
    plt.ylabel('Auc Score')
    plt.xlabel('lambda')
    plt.show()  
    return opt_C


# In[32]:


def logistic_test(x_train, y_train, x_test, y_test, penal, optimal_C):
    logistic = LogisticRegression(penalty=penal, C=optimal_C)
    logistic.fit(x_train, y_train)
    prediction = logistic.predict(x_test)
    print("The accuracy of the model is:", accuracy_score(y_test, prediction)*100)
    
    plot_confusion_matrix(y_test, prediction)
    plt.show()
    return accuracy_score(y_test, prediction)*100


# In[37]:


# a1 = logistic_train(x_train_bow, x_cv_bow, y_train, y_cv, penal='l2')


# In[36]:


b1 = logistic_test(x_train_bow, y_train, x_test_bow, y_test, penal='l2', optimal_C=a1)


# In[ ]:


a2 = logistic_train(x_train_tfidf, x_cv_tfidf, y_train, y_cv, penal='l2')


# In[38]:


b2 = logistic_test(x_train_tfidf, y_train, x_test_tfidf, y_test, penal='l2', optimal_C=a2)


# In[39]:


t = PrettyTable()
t.field_names = ["Model", "Hyperparameter", "Accuracy"]
t.add_row(["Logistic regression using BOW", a1, b1])
t.add_row(["Logistic regression using Tf-idf", a2, b2])
print(t)


# ## Decision Trees

# In[40]:


def dt_train(x_train, x_cv, y_train, y_cv):
    samples = [5, 10, 50, 100, 500]
    depth = [5, 10, 50, 100]
    accuracy_cv = []
    est = []
    dep = []

    for i in samples:
        for j in depth:
            dt = DecisionTreeClassifier(min_samples_split=i, max_depth=j)
            dt.fit(x_train, y_train)
            prediction = dt.predict(x_cv)
            acc_cv = accuracy_score(y_cv, prediction)
            accuracy_cv.append(acc_cv)
            est.append(i)
            dep.append(j)
    x = pd.DataFrame()
    x['Estimators'] = est
    x['Depth'] = dep
    x['Accuracy'] = accuracy_cv
    print(x)


# In[41]:


def dt_test(x_train, y_train, x_test, y_test, optimal_samples, optimal_depth):
    dt = DecisionTreeClassifier(min_samples_split=optimal_samples, max_depth=optimal_depth)
    dt.fit(x_train, y_train)
    prediction = dt.predict(x_test)
    print("The accuracy of the model is:", accuracy_score(y_test, prediction)*100)
    plot_confusion_matrix(y_test, prediction)
    plt.show()
    return accuracy_score(y_test, prediction)*100


# In[42]:


dt_train(x_train_bow, x_cv_bow, y_train, y_cv)


# In[43]:


b1 = dt_test(x_train_bow, y_train, x_test_bow, y_test, optimal_samples=5, optimal_depth=100)


# In[ ]:


dt_train(x_train_tfidf, x_cv_tfidf, y_train, y_cv)


# In[44]:


b2 = dt_test(x_train_tfidf, y_train, x_test_tfidf, y_test, optimal_samples=5, optimal_depth=100)


# In[45]:


t = PrettyTable()
t.field_names = ["Model", "Hyperparameter", "Accuracy"]
t.add_row(["Decision tree using BOW", "Estimator and Depth - 100 and 5", "90.83358501963154"])
t.add_row(["Decision tree using Tf-idf", "Estimator and Depth - 100 and 5", "89.975838115373"])
print(t)


# ## Random Forest

# In[46]:


def rf_train(x_train, x_cv, y_train, y_cv):
    estimators = [5, 10, 50, 100, 500, 600]
    depth = [5, 10, 50, 100]
    accuracy_cv = []
    est = []
    dep = []

    for i in estimators:
        for j in depth:
            rf = RandomForestClassifier(n_estimators=i, max_depth=j, class_weight='balanced', n_jobs=-1)
            rf.fit(x_train, y_train)
            prediction = rf.predict(x_cv)
            acc_cv = accuracy_score(y_cv, prediction)
            est.append(i)
            dep.append(j)
            accuracy_cv.append(acc_cv)
    x = pd.DataFrame()
    x['Estimators'] = est
    x['Depth'] = dep
    x['Accuracy'] = accuracy_cv
    print(x)


# In[47]:


def rf_test(x_train, y_train, x_test, y_test, optimal_estimators, optimal_depth):
    rf = RandomForestClassifier(n_estimators=optimal_estimators, max_depth=optimal_depth, class_weight='balanced', n_jobs=-1)
    rf.fit(x_train, y_train)
    prediction = rf.predict(x_test)
    print("The accuracy of the model is:", accuracy_score(y_test, prediction)*100)
    
    plot_confusion_matrix(y_test, prediction)
    plt.show()
    return accuracy_score(y_test, prediction)*100


# In[ ]:


rf_train(x_train_bow, x_cv_bow, y_train, y_cv)


# In[48]:


b1 = rf_test(x_train_bow, y_train, x_test_bow, y_test, optimal_estimators=600, optimal_depth=100)


# In[49]:


rf_train(x_train_tfidf, x_cv_tfidf, y_train, y_cv)


# In[50]:


b2 = rf_test(x_train_tfidf, y_train, x_test_tfidf, y_test, optimal_estimators=500, optimal_depth=100)


# In[51]:


t = PrettyTable()
t.field_names = ["Model", "Hyperparameter", "Accuracy"]
t.add_row(["Random forest using BOW", "Estimator and Depth - 600 and 100", b1])
t.add_row(["Random forest using Tf-idf", "Estimator and Depth - 500 and 100", b2])
print(t)


# # K Nearest Neighbor 

# In[57]:


def knn_train(x_train, x_cv, y_train, y_cv, algo):
    k = []
    accuracy_cv = []

    for i in range(2, 25, 2):
        neighbor = KNeighborsClassifier(n_neighbors=i, algorithm=algo)
        neighbor.fit(x_train, y_train)
        
        prediction = neighbor.predict(x_cv)
        
        acc_cv = accuracy_score(y_cv, prediction)
        k.append(i)
        accuracy_cv.append(acc_cv)
    opt_k = k[accuracy_cv.index(max(accuracy_cv))]
    x = pd.DataFrame()
    x['K'] = k
    x['Accuracy'] = accuracy_cv
    print(x)    
    
    plt.plot(k, accuracy_cv, 'b-', label="Cross Validation Data")
    plt.legend(loc='lower right')
    plt.title("K v/s Auc Score")
    plt.ylabel('Auc Score')
    plt.xlabel('K')
    plt.show()
    return opt_k


# In[62]:


def knn_test(x_train, y_train, x_test, y_test, algo, optimal_k):
    neighbor = KNeighborsClassifier(n_neighbors=optimal_k, algorithm=algo) 
    neighbor.fit(x_train, y_train)
    prediction = neighbor.predict(x_test)
    print("The accuracy of the model is:", accuracy_score(y_test, prediction)*100)
    
    plot_confusion_matrix(y_test, prediction)
    plt.show()
    return accuracy_score(y_test, prediction)*100


# In[ ]:


a2 = knn_train(x_train_tfidf, x_cv_tfidf, y_train, y_cv, algo='brute')


# In[ ]:


a1 = knn_train(x_train_bow, x_cv_bow, y_train, y_cv, algo='brute')


# In[65]:


b1 = knn_test(x_train_bow, y_train, x_test_bow, y_test, algo='brute', optimal_k=5)


# In[66]:


b2 = knn_test(x_train_tfidf, y_train, x_test_tfidf, y_test, algo='brute', optimal_k=5)


# In[67]:


t = PrettyTable()
t.field_names = ["Model", "Hyperparameter", "Accuracy"]
t.add_row(["KNN using BOW", a1, b1])
t.add_row(["KNN Tf-idf", a2, b2])
print(t)


# ### Inference

# In[68]:


t = PrettyTable()
t.field_names = ["Model", "Hyperparameter", "Accuracy"]
t.add_row(["Multinomial Naive bayes using BOW", "alpha - 0.0001", "97.64421624886741"])
t.add_row(["Multinomial Naive bayes using Tf-idf", "alpha - 0.00005", "97.65327695560254"])
t.add_row(["Bernoulli Naive bayes using BOW", "alpha - 0.0001", "97.83449109030504"])
t.add_row(["Bernoulli Naive bayes using Tf-idf", "alpha - 0.0001", "97.83449109030504"])
t.add_row(["Linear SVM using BOW", "C - 0.0001", "97.67441860465115"])
t.add_row([" Linear SVM using TF-idf", "C - 0.00001", "98.05194805194806"])
t.add_row(["Logistic regression using BOW", "lambda - 500", "97.37541528239203"])
t.add_row(["Logistic regression using Tf-idf", "lamda - 5000", "97.1126547870734"])
t.add_row(["Decision tree using BOW", "Estimator and Depth - 100 and 5", "90.83358501963154"])
t.add_row(["Decision tree using Tf-idf", "Estimator and Depth - 100 and 5", "89.975838115373 "])
t.add_row(["Random forest using BOW", "Estimator and Depth - 600 and 100", "94.98338870431894"])
t.add_row(["Random forest using Tf-idf", "Estimator and Depth - 500 and 100", "96.97674418604652"])
t.add_row(["KNN using BOW", "k - 2", "76.41800060404712"])
t.add_row(["KNN Tf-idf", "k - 2", "85.82301419510722"])
print(t)


# # The main objective was to do sentiment analysis on various Machine learning models, among all the machine learning models used Support Vector machine using Tf-idf vectorization performed well with 98% accuracy. 

# In[ ]:




