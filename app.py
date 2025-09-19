# ==============================================================================
# 1. SETUP & IMPORTS
# ==============================================================================
# This section imports all the necessary tools and loads our secret API key.

import streamlit as st
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain, SequentialChain

# Load environment variables from the .env file.
# This is how we get our secret GOOGLE_API_KEY.
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
import google.generativeai as genai
genai.configure(api_key=GOOGLE_API_KEY)

# ==============================================================================
# 2. AI & LANGCHAIN SETUP
# ==============================================================================
# This is where we hire our AI "brain" and build the "assembly line" for it.

# Initialize our AI model (the "brain")
# The 'llm' variable now holds our connection to the Google Gemini model.
llm = ChatGoogleGenerativeAI(model="models/gemini-1.5-pro-latest", temperature=0.7)


# --- CHAIN 1: Topic Decomposition ---
# Breaks down the main topic into smaller sub-topics.
template1 = """
You are an expert tutor. Your job is to break down a complex topic into a logical sequence of sub-topics for a student.
Given the Subject '{subject}' and the main Topic '{topic}', please generate a numbered list of essential sub-topics.

Example:
Subject: Biology
Topic: The Human Heart
Output:
1. Anatomy of the Heart (Chambers, Valves)
2. The Cardiac Cycle (Systole and Diastole)
3. Blood Flow Through the Heart
4. Electrical Conduction System

Your turn:
Subject: {subject}
Topic: {topic}
"""
prompt1 = PromptTemplate(input_variables=['subject', 'topic'], template=template1)
chain1 = LLMChain(llm=llm, prompt=prompt1, output_key='sub_topics')

# --- CHAIN 2: Schedule Generation ---
# Creates a day-by-day schedule from the sub-topics.
template2 = """
You are a study planner. Based on the following list of sub-topics and a given number of days, create a day-by-day study schedule.
Group related sub-topics together if the number of days is limited. Allocate topics logically across the {days} days.

Sub-topics:
{sub_topics}

Available Days: {days}

Output a day-by-day schedule. For example:
Day 1: Anatomy of the Heart (Chambers, Valves)
Day 2: The Cardiac Cycle (Systole and Diastole)
...
"""
prompt2 = PromptTemplate(input_variables=['sub_topics', 'days'], template=template2)
chain2 = LLMChain(llm=llm, prompt=prompt2, output_key='schedule')

# --- CHAIN 3: Resource & Quiz Generation ---
# Enriches the schedule with links and multiple-choice questions.
template3 = """
You are a resource curator and quiz master. For the given study schedule, your job is to flesh out each day's plan.
For each day, you must provide:
1.  **A concise, helpful article link** that explains the topic.
2.  **A link to an engaging YouTube video** tutorial on the topic.
3.  **Two multiple-choice quiz questions** with 3 options each (a, b, c) to test understanding. Mark the correct answer clearly with an asterisk (*).

Here is the schedule:
{schedule}

Generate the final, detailed study plan using markdown formatting.
"""
prompt3 = PromptTemplate(input_variables=['schedule'], template=template3)
chain3 = LLMChain(llm=llm, prompt=prompt3, output_key='final_plan')

# --- THE OVERALL ASSEMBLY LINE (SequentialChain) ---
# Connects all our chains in order: chain1 -> chain2 -> chain3.
overall_chain = SequentialChain(
    chains=[chain1, chain2, chain3],
    input_variables=['subject', 'topic', 'days'],
    output_variables=['sub_topics', 'schedule', 'final_plan'],
    verbose=True # Shows the chain's work in the terminal, which is useful for debugging.
)


# ==============================================================================
# 3. STREAMLIT APP INTERFACE
# ==============================================================================
# This is the code for the web page "face" of our app.

# Set the title and a little intro text
st.title('🤖 AI Personalized Study Planner 📚')
st.write("Tell me what you want to study, and I'll create a personalized plan for you!")

# --- User Input Form ---
st.header("Enter Your Study Details")
subject = st.text_input("Subject (e.g., Physics)")
topic = st.text_input("Specific Topic (e.g., Newtonian Mechanics)")
days = st.number_input("How many days do you have?", min_value=1, max_value=30, value=7)

# --- Generate Button & Output ---
generate_button = st.button("Generate My Study Plan!")

if generate_button:
    # Check if all fields are filled
    if subject and topic and days:
        with st.spinner("Crafting your personalized study plan... This might take a moment! 🧙‍♂️"):
            try:
                # Run the entire chain with the user's input
                response = overall_chain({
                    'subject': subject,
                    'topic': topic,
                    'days': days
                })
                
                # Get the final plan from the response
                final_plan = response['final_plan']

                st.header("🎉 Your Personalized Study Plan! 🎉")
                st.markdown(final_plan) # Use markdown to display links and formatting correctly

            except Exception as e:
                st.error(f"An error occurred: {e}")
                st.error("Oops! Something went wrong. Please try again with a different topic or check your API key.")
    else:
        st.warning("Please fill in all the fields above to generate a plan.")