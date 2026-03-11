from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate, load_prompt
from dotenv import load_dotenv
import streamlit as st
import numpy as np

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash-lite"
)

st.header("!! ML Assist Tool !!")

# user_input = st.text_input("Enter the your Q. ")

topic_input = st.selectbox("Select Topic",["Linear Regression","Logistic Regression", "Random Forest Regression", "Decision Tree Regression", "XGBoost Regressor"])
style_input = st.selectbox("Select Style",["Beginner Friendly","Technical", "code oriented", "mathematical"])
length_input = st.selectbox("Select Length",["Short (1-2 paragraph)","medium (2-3 paragraph)", "long (upto 5 paragraph)"])
lang_input = st.selectbox("Select Language",["English","Hindi", "Urdu", "Chinese", "Japanese","French"])

# prompt tempplpate --
# Instead of making main file bulky, make a .py and jason file for template, to make it reusable ---
# so, I am removing template from here and making prompt.py and prompt.json file for the same. Check it

# Importing json file --->
template = load_prompt("prompt.json")
# Fill placeholders

prompt = template.invoke({'topic_input':topic_input,'style_input':style_input,'length_input':length_input,'lang_input':lang_input})

if st.button("Go -->"):
    result = model.invoke(prompt)
    st.write(result.content)