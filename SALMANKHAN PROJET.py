#!/usr/bin/env python
# coding: utf-8

# # MACHINE LEARNING PROJECT - *Sentiment analysis on Amazon food reviews*

# ## GROUP MEMBERS :
# 

# ### SALMAN KHAN --71913631J

# ### MITHUN UPADHYAY-71913671H

# ### GAURAV THAKUR-71824864D

# # Reducing the data size

# In[1]:


import pandas
import random
df = pandas.read_csv("C:/Users/SALMAN KHAN/salman final year project/Reviews.csv")
df.head()


# In[2]:


n = df.shape[0]
s = int(n / 10)
print("Original data size - ", df.shape)


# In[ ]:





# In[3]:


skip = sorted(random.sample(range(n), n-s))
df1 = pandas.read_csv("C:/Users/SALMAN KHAN/salman final year project/Reviews.csv", skiprows = skip)


# In[4]:


print("Reduced data size - ", df1.shape)


# In[5]:


#from google.colab import files
df1.to_csv('Reviews1.csv') 
#files.download('Reviews.csv') 


# # 1. Importing libraries

# In[6]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from wordcloud import WordCloud
import re
import nltk
from nltk.corpus import stopwords
from nltk.corpus import wordnet
nltk.download('punkt')
nltk.download('wordnet')
nltk.download('averaged_perceptron_tagger')
nltk.download('stopwords')
from nltk.stem.wordnet import WordNetLemmatizer
from sklearn.utils import resample
     


# In[7]:


# !pip install WordCloud


# ## Data Exploration

# In[8]:


df = pd.read_csv("C:/Users/SALMAN KHAN/salman final year project/Reviews.csv")
df.head()


# In[9]:


df.shape


# In[10]:


df.info()


# In[11]:


df.describe()


# ## Data Visualisation

# In[12]:


score = df.groupby('Score')[['Id']].count()
score.reset_index(inplace = True)
score.rename(columns = {'Id' : 'Count', 'Score' : 'Rating'}, inplace = True)
fig1 = px.bar(score, x = 'Rating', y = 'Count', title = 'Distribution of Ratings')
fig1.show()



# In[13]:


df['Date'] = pd.to_datetime(df['Time'],unit = 's')
df['Year'] = pd.DatetimeIndex(df['Date']).year
year = df.groupby('Year')[['Id']].count()
year.reset_index(inplace = True)
year.rename(columns = {'Id' : 'Number of Reviews'}, inplace = True)
fig2 = px.line(year, x = 'Year', y = 'Number of Reviews', title = 'Review trend from 1999 to 2012')
fig2.show()
     


# In[14]:


year_score = df.groupby(['Year', 'Score'])[["Id"]].count()
year_score.reset_index(inplace = True)
year_score.rename(columns = {'Id' : 'Number of Reviews', 'Score' : 'Rating'}, inplace = True)
fig3 = px.line(year_score, x = 'Year', y = 'Number of Reviews', color = 'Rating', title = 'Review trend of the Ratings from 1999 to 2012')
fig3.show()


# In[15]:


df_target = df.copy()#[df['Score'] != 3]
t = df['Score'].apply(lambda x: 'Positive' if x > 3 else ('Negative' if x < 3 else 'Neutral'))
df_target['Target'] = t
target = df_target.groupby('Target')[['Id']].count()
target.reset_index(inplace = True)
target.rename(columns = {'Id' : 'Number of Reviews', 'Target' : 'Score'}, inplace = True)
fig4 = px.bar(target, x = 'Score', y = 'Number of Reviews', title = 'Distribution of Target variable')
fig4.show()


# In[16]:


df_words = df_target.Text.apply(lambda x: len(x.split(" ")))
df_words = df_words.to_frame()
df_words.rename(columns = {'Text' : 'Length of words'}, inplace = True)
fig5 = px.histogram(df_words, x = 'Length of words', nbins = 100, title = 'Distribution of number of words per review')
fig5.show()


# In[17]:


word_cloud_text = ''.join(df_target['Text'])
wordcloud = WordCloud(max_font_size = 100,
                      max_words = 200,
                      background_color = "black",
                      scale = 10,
                      width = 800,
                      height = 400
                     ).generate(word_cloud_text)

plt.figure(figsize = (20, 10))
plt.imshow(wordcloud)
plt.axis("off")
plt.show()


# ## Handling imbalanced data

# In[18]:


newdf = df_target.groupby('Target')

for i,j in newdf:
    if i == "Negative":
        newdf_neg = j
    if i == "Neutral":
        newdf_neu = j
    if i == "Positive":
        newdf_pos = j


# In[19]:


res1 = resample(newdf_neg, n_samples= 44000, replace=True, random_state=42)


# In[20]:


res2 = resample(newdf_neu, n_samples= 44000, replace=True, random_state=42)
res21 = resample(newdf_neu, n_samples= 8000, replace=True, random_state=42)


# In[21]:


res31 = resample(newdf_pos, n_samples= 8000, replace=True, random_state=42)


# In[22]:


new_df = pd.concat([res1, newdf_pos, res2])


# In[23]:


new_df1 = pd.concat([res21, newdf_neg, res31])


# In[24]:


target = new_df1.groupby('Target')[['Id']].count()
target.reset_index(inplace = True)
target.rename(columns = {'Id' : 'Number of Reviews', 'Target' : 'Score'}, inplace = True)
fig5 = px.bar(target, x = 'Score', y = 'Number of Reviews', title = 'Distribution of Target variable')
fig5.show()


# In[25]:


target = new_df.groupby('Target')[['Id']].count()
target.reset_index(inplace = True)
target.rename(columns = {'Id' : 'Number of Reviews', 'Target' : 'Score'}, inplace = True)
fig5 = px.bar(target, x = 'Score', y = 'Number of Reviews', title = 'Distribution of Target variable')
fig5.show()


# In[26]:


new_df.shape


# In[27]:


new_df1.shape


# ## 4. Data cleaning and Text Preprocessing

# In[28]:


#removing rows where HelpfulnessNumerator > HelpfulnessDenominator
df_final = new_df1[new_df1['HelpfulnessNumerator'] <= new_df1['HelpfulnessDenominator']]
df_final.shape
     


# In[29]:


def removeHtml(sentence): 
    pattern = re.compile('<.*?>')
    cleaned_text = re.sub(pattern,' ',sentence)
    return cleaned_text


# In[30]:


def removePunctuations(sentence):
    cleaned_text  = re.sub('[^a-zA-Z]',' ',sentence)
    return cleaned_text


# In[31]:


def removeNumbers(sentence):
    sentence = re.sub("\S*\d\S*", " ", sentence).strip()
    return sentence


# In[32]:


def removeURL(sentence):
    text = re.sub(r"http\S+", " ", sentence)
    sentence = re.sub(r"www.\S+", " ", text)
    return sentence


# In[33]:


def removePatterns(sentence): 
    cleaned_text  = re.sub("\s*\b(?=\w*(\w)\1{2,})\w*\b",' ',sentence)
    return cleaned_text


# In[34]:


def decontracted(x):
    x = str(x).lower()
    x = x.replace(",000,000", " m").replace(",000", " k").replace("′", "'").replace("’", "'")\
                           .replace("won't", " will not").replace("cannot", " can not").replace("can't", " can not")\
                           .replace("n't", " not").replace("what's", " what is").replace("it's", " it is")\
                           .replace("'ve", " have").replace("'m", " am").replace("'re", " are")\
                           .replace("he's", " he is").replace("she's", " she is").replace("'s", " own")\
                           .replace("%", " percent ").replace("₹", " rupee ").replace("$", " dollar ")\
                           .replace("€", " euro ").replace("'ll", " will").replace("how's"," how has").replace("y'all"," you all")\
                           .replace("o'clock"," of the clock").replace("ne'er"," never").replace("let's"," let us")\
                           .replace("finna"," fixing to").replace("gonna"," going to").replace("gimme"," give me").replace("gotta"," got to").replace("'d"," would")\
                           .replace("daresn't"," dare not").replace("dasn't"," dare not").replace("e'er"," ever").replace("everyone's"," everyone is")\
                           .replace("'cause'"," because")
    
    x = re.sub(r"([0-9]+)000000", r"\1m", x)
    x = re.sub(r"([0-9]+)000", r"\1k", x)
    return x
     


# In[35]:


default_stopwords = set(stopwords.words('english'))
excluding = set(['against','not','don', "don't",'ain', 'aren', "aren't", 'couldn', "couldn't", 'didn', "didn't",
             'doesn', "doesn't", 'hadn', "hadn't", 'hasn', "hasn't", 'haven', "haven't", 'isn', "isn't", 
             'mightn', "mightn't", 'mustn', "mustn't", 'needn', "needn't",'shouldn', "shouldn't", 'wasn',
             "wasn't", 'weren', "weren't", 'won', "won't", 'wouldn', "wouldn't"])
custom_stopwords = default_stopwords - excluding


# In[36]:


lemmatizer = WordNetLemmatizer()
def pos_tagger(nltk_tag):
    if nltk_tag.startswith('J'):
        return wordnet.ADJ
    elif nltk_tag.startswith('V'):
        return wordnet.VERB
    elif nltk_tag.startswith('N'):
        return wordnet.NOUN
    elif nltk_tag.startswith('R'):
        return wordnet.ADV
    else:          
        return None
def lemmatize_sent(i):
  pos_tagged = nltk.pos_tag(nltk.word_tokenize(i))  
  wordnet_tagged = list(map(lambda x: (x[0], pos_tagger(x[1])), pos_tagged))
  lemmatized_sentence = []
  for word, tag in wordnet_tagged:
    if tag is None:
        lemmatized_sentence.append(word)
    else:        
        lemmatized_sentence.append(lemmatizer.lemmatize(word, tag))
  lemmatized_sentence = " ".join(lemmatized_sentence)
  return lemmatized_sentence


# In[37]:


preprocessed_text = [] 
stemed_word = ' '

for text in df_final['Text'].values:
    filtered_sentence = []
    text = decontracted(text)
    text = removeNumbers(text)
    text = removeHtml(text)
    text = removeURL(text)
    text = removePunctuations(text)
    text = removePatterns(text)
    
    for cleaned_words in text.split():
      if((cleaned_words not in custom_stopwords)):
        lematized_word = lemmatize_sent(cleaned_words)
        filtered_sentence.append(lematized_word)
    text = " ".join(filtered_sentence)  
    preprocessed_text.append(text.strip())


# In[39]:


df_final['Cleaned_text'] = preprocessed_text
df_final.head()


# In[40]:


df_final['Text'][202448]


# In[41]:


df_final['Cleaned_text'][507424]


# In[42]:


df_final_words = df_final.Cleaned_text.apply(lambda x: len(x.split(" ")))
df_final_words = df_final_words.to_frame()
df_final_words.rename(columns = {'Cleaned_text' : 'Length of words'}, inplace = True)
fig6 = px.histogram(df_final_words, x = 'Length of words', nbins = 100, title = 'Distribution of number of words per review after Data preprocessing')
fig6.show()


# ## 5. Saving preprocessed dataset

# In[43]:


df_final.to_csv('preprocessed1.csv') 
# files.download('preprocessed1.csv')


# In[44]:


df2 = pd.read_csv("preprocessed1.csv")


# In[45]:


df2.head()


# In[ ]:




