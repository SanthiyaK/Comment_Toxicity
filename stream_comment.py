import streamlit as st
import pandas as pd
import numpy as np
import re
import json
from tensorflow import keras
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import tokenizer_from_json
import os
from sklearn.metrics import classification_report

# ------------------------- Utilities -------------------------
@st.cache_data
def clean_text(txt):
    if pd.isna(txt):
        return ''
    text = str(txt)
    text = text.lower()
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
    text = re.sub(r'<.*?>', ' ', text)
    text = re.sub(r"[^a-z\s]", ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

@st.cache_resource
def load_tokenizer(path='keras_tokenizer.json'):
    if not os.path.exists(path):
        st.warning(f"Tokenizer file not found at {path}. Some features will be disabled.")
        return None
    with open(path, 'r') as f:
        data = f.read()   # ✅ read raw string instead of json.load
    return tokenizer_from_json(data)

@st.cache_resource
def load_model_safe(path):
    if not os.path.exists(path):
        st.warning(f"Model file not found at {path}.")
        return None
    return keras.models.load_model(path)

@st.cache_data
def load_reports(lstm_path='val_report_lstm.txt', cnn_path='val_report_cnn.txt'):
    reports = {}
    if os.path.exists(lstm_path):
        with open(lstm_path, 'r') as f:
            reports['LSTM'] = f.read()
    if os.path.exists(cnn_path):
        with open(cnn_path, 'r') as f:
            reports['CNN'] = f.read()
    return reports

# ------------------------- App layout -------------------------
st.set_page_config(page_title='Toxicity Classifier Demo', layout='wide')
st.title('Toxicity Detection — Streamlit Demo')

# Sidebar: options & model selection
st.sidebar.header('Model & Settings')
model_choice = st.sidebar.selectbox('Select model', ['LSTM', 'CNN'])
threshold = st.sidebar.slider('Label threshold', 0.1, 0.9, 0.5, 0.05)
show_probs = st.sidebar.checkbox('Show probabilities', value=True)

# Load resources
tokenizer = load_tokenizer('C:/Users/HP/project5/keras_tokenizer.json')
lstm_model = load_model_safe('C:/Users/HP/project5/lstm_toxicity_model.h5')
cnn_model = load_model_safe('C:/Users/HP/project5/cnn_toxicity_model.h5')
reports = load_reports()

# Load data for insights if available
train_path = 'train (1).csv'
train_df = None
if os.path.exists(train_path):
    train_df = pd.read_csv(train_path)
    if 'clean_text' not in train_df.columns:
        train_df['clean_text'] = train_df['comment_text'].fillna('').astype(str).apply(clean_text)

# Main columns
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader('Enter a comment to analyze')
    user_text = st.text_area('Type or paste a comment here', height=150)

    sample_buttons = st.columns(3)
    if sample_buttons[0].button('Sample: Insult'):
        user_text = 'you are an idiot and your code is trash'
    if sample_buttons[1].button('Sample: Non-toxic'):
        user_text = 'thank you for your help — that was really useful'
    if sample_buttons[2].button('Sample: Threat'):
        user_text = 'i will find you and make you pay'

    if st.button('Predict'):
        if tokenizer is None:
            st.error('Tokenizer not found. Upload a keras_tokenizer.json to the same folder as this script.')
        else:
            cleaned = clean_text(user_text)
            seq = tokenizer.texts_to_sequences([cleaned])
            max_len = 200
            pad = pad_sequences(seq, maxlen=max_len, padding='post', truncating='post')

            model = lstm_model if model_choice == 'LSTM' else cnn_model
            if model is None:
                st.error(f'{model_choice} model file not found. Place the corresponding .h5 file next to this script.')
            else:
                preds = model.predict(pad)[0]
                labels = ['toxic','severe_toxic','obscene','threat','insult','identity_hate']
                df_out = pd.DataFrame({'label': labels, 'probability': preds})
                df_out['pred'] = (df_out['probability'] >= threshold).astype(int)

                st.markdown('**Cleaned input:**')
                st.write(cleaned)

                st.markdown('**Predictions**')
                st.table(df_out[['label','pred']].set_index('label'))
                if show_probs:
                    st.markdown('**Probabilities**')
                    st.table(df_out[['label','probability']].set_index('label'))

with col2:
    st.subheader('Model & Reports')
    st.write('Selected model: ', model_choice)
    if model_choice in reports:
        st.markdown('**Validation classification report**')
        st.code(reports[model_choice])
    else:
        st.info('No saved validation report found. If you have val_report_lstm.txt or val_report_cnn.txt place them next to this script.')

# Data insights section
st.markdown('---')
st.header('Data Insights & Samples')
if train_df is None:
    st.warning('train (1).csv not found in app folder. Place the training CSV here to enable data insights.')
else:
    st.subheader('Class distribution (counts)')
    labels = ['toxic','severe_toxic','obscene','threat','insult','identity_hate']
    counts = train_df[labels].sum().sort_values(ascending=False)
    st.bar_chart(counts)

    st.subheader('Sample comments')
    sample_n = st.number_input('Number of samples to show', min_value=3, max_value=20, value=6)
    show_df = train_df[['comment_text','clean_text'] + labels].sample(sample_n, random_state=42)
    st.dataframe(show_df.reset_index(drop=True))

# Batch prediction on sample file (optional)
st.markdown('---')
st.header('Batch prediction (optional)')
uploaded = st.file_uploader('Upload a CSV with a column named comment_text to run batch predictions', type=['csv'])
if uploaded is not None:
    df_up = pd.read_csv(uploaded)
    if 'comment_text' not in df_up.columns:
        st.error('Uploaded CSV must contain a column named comment_text')
    else:
        df_up['clean_text'] = df_up['comment_text'].fillna('').astype(str).apply(clean_text)
        if tokenizer is None:
            st.error('Tokenizer missing. Cannot perform batch predictions.')
        else:
            seqs = tokenizer.texts_to_sequences(df_up['clean_text'].tolist())
            pad_seqs = pad_sequences(seqs, maxlen=200, padding='post', truncating='post')
            model = lstm_model if model_choice == 'LSTM' else cnn_model
            if model is None:
                st.error('Model file missing. Cannot perform batch predictions.')
            else:
                preds = model.predict(pad_seqs)
                df_preds = pd.DataFrame(preds, columns=labels)
                for c in labels:
                    df_preds[c+'_pred'] = (df_preds[c] >= threshold).astype(int)
                out = pd.concat([df_up[['comment_text']], df_preds], axis=1)
                st.dataframe(out.head(200))
                csv = out.to_csv(index=False).encode('utf-8')
                st.download_button('Download predictions CSV', data=csv, file_name='predictions.csv')

st.markdown('---')
st.caption('This demo expects the following files in the same folder:')
st.write('- train (1).csv (optional, for data insights)')
st.write('- keras_tokenizer.json (required)')
st.write('- lstm_toxicity_model.h5 (required for LSTM)')
st.write('- cnn_toxicity_model.h5 (required for CNN)')
st.write('- val_report_lstm.txt / val_report_cnn.txt (optional)')

st.markdown('### How to run')
st.code("""
# Install dependencies (recommended to use a virtualenv)
pip install streamlit tensorflow pandas scikit-learn

# Run the app
streamlit run stream_comment.py
""")
