import streamlit as st
import pandas as pd
import re
#import emoji
import string
from transformers import AutoTokenizer, TFAutoModel, pipeline
import tensorflow as tf
from datasets import Dataset


def mapSentiment(x):
    if x == 'Negative':
        return 'I am hostile'
    elif x == 'Positive':
        return 'I am supportive'
    else:
        return ''

## Load a sentiment-analysis pipeline using a pre-trained BERT model
sentiment_analysis = pipeline('sentiment-analysis', model='cardiffnlp/twitter-roberta-base-sentiment')
## Initialize the emotion detection pipeline
emotion_pipeline = pipeline("text-classification", model="j-hartmann/emotion-english-distilroberta-base", return_all_scores=True)

# Function to get sentiment using the BERT model and return descriptive labels
def label_sentiment_bert(hashtag):
    result = sentiment_analysis(hashtag)[0]
    label_map = {
        'LABEL_0': 'Negative',
        'LABEL_1': 'Neutral',
        'LABEL_2': 'Positive'
    }
    return label_map[result['label']]

def get_top_emotion(comment):
    emotions = emotion_pipeline(comment)[0]  # Get the list of emotions
    top_emotion = max(emotions, key=lambda x: x['score'])  # Find the top emotion
    return top_emotion['label']  # Return only the label

def remove_urls(text):
    return re.sub(r'http\S+', '', text)

def handle_mentions(text, placeholder="@user"):
    return re.sub(r'(@\w+)', placeholder, text)

emojis_df = pd.read_csv("emoji_df.csv")
emoji_dict = dict(zip(emojis_df['emoji'], emojis_df['name']))


def normalizeText(text):
    text = remove_urls(text)
    text = handle_mentions(text)
    text = text.replace('_', '')
 #   text = ' '.join([emoji.demojize(token).translate(str.maketrans('', '', string.punctuation)) if emoji.is_emoji(token) else token for token in text.split(' ')])
    text = ' '.join([emoji_dict[token] if token in emoji_dict else token for token in text.split(' ')])
    text = text.encode(encoding="ascii",errors="ignore").decode()
    
    return text.lower()


class BERTForBinaryClassification(tf.keras.Model):
    def __init__(self, bert_model):
        super(BERTForBinaryClassification, self).__init__()
        self.bert = bert_model
        # self.dropout = tf.keras.layers.Dropout(0.3)
        self.dense = tf.keras.layers.Dense(1, activation='sigmoid')

    def call(self, inputs, training=False):
        output = self.bert(inputs, training=training)[1]
        # output = self.dropout(output[1], training=training)
        return self.dense(output)

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
tokenizer.add_special_tokens({"additional_special_tokens": ["@user"]})
#, "<Positive>", "<Negative>", "<Neutral>"


def tokenize(batch):
    return tokenizer(batch["Comment"], padding=True, truncation=True)

# Prepare TensorFlow datasets
def order(inp):
    data = list(inp.values())
    return {
        'input_ids': data[1],
        'attention_mask': data[2],
        'token_type_ids': data[3]
    }, data[0]

# Define and compile model

model = TFAutoModel.from_pretrained("bert-base-uncased")
model.resize_token_embeddings(len(tokenizer))

classifier = BERTForBinaryClassification(model)

classifier.compile(
    optimizer=tf.keras.optimizers.legacy.Adam(learning_rate=1e-5),
    loss=tf.keras.losses.BinaryCrossentropy(),
    metrics=['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall(), tf.keras.metrics.AUC()]
)

classifier.load_weights('final_final/final.weights')

def check_cb(comment):
    df = pd.DataFrame({'Comment': [comment['text']], 'CB': [None]})
    df['Comment'] = df['Comment'].apply(normalizeText)
    df['BERT_Sentiment'] = df['Comment'].apply(label_sentiment_bert).apply(mapSentiment)
    df['Top_Emotion'] = df['Comment'].apply(get_top_emotion)

    df['Comment'] = '[CLS]' + df['Comment']  + ' [SEP] ' + df['BERT_Sentiment'].astype(str) + ' [SEP] ' + df['Top_Emotion'].astype(str)

    hg_dataset = Dataset.from_pandas(df)
    dataset_encoded = hg_dataset.map(tokenize, batched=True, batch_size=None)
    dataset_encoded.set_format('tf', columns=['input_ids', 'attention_mask', 'token_type_ids', 'CB'])

    predict_dataset = tf.data.Dataset.from_tensor_slices(dataset_encoded[:])
    predict_dataset = predict_dataset.batch(8).map(order, num_parallel_calls=tf.data.AUTOTUNE)

    predicted = classifier.predict(predict_dataset)

    result = predicted[0][0]

    print(result)
    return result >= 0.5

def add_comment(comment):
    isCyberbullying = check_cb(comment)
    if not isCyberbullying:
        st.session_state.comments.append(comment)
    else:
        st.session_state.comments.append({
            "text": '<Comment Blocked>',
            "user": 'System'
        })
        st.session_state.banned = True

if 'comments' not in st.session_state:
    st.session_state.comments = [
        {
            "text": "You look stunning 🥰🥰",
            "user": "Aron"
        },
        {
            "text": "Everyone is here on earth for a reason Love",
            "user": "Becky"
        },
        {
            "text": "It's called late puberty,",
            "user": "Cathy"
        },
        {
            "text": "I'm so proud of you 👍",
            "user": "David"
        }
    ]

if 'banned' not in st.session_state:
    st.session_state.banned = False

st.title("Instagram comment filter")

with st.container():
    st.subheader("Post comments below!")
    for comment in st.session_state.comments:
        with st.chat_message(comment['user']):
            st.write(comment['text'])

if st.session_state.banned:
    st.warning('Your comment was blocked for breaking our community guidelines.')

comment = st.chat_input("Add a comment", key="comment_input", disabled=st.session_state.banned)
if comment:
    commentDict = {
        "text": comment,
        "user": "User"
    }
    add_comment(commentDict)
    st.rerun()