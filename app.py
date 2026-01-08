import streamlit as st
import pandas as pd
import joblib
import os
import streamlit_authenticator as stauth
from streamlit_option_menu import option_menu
import yaml

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="Future Bank", page_icon="💸", layout="wide")

# --- CUSTOM CSS & BACKGROUND ---
background_image = "https://img.dunya.com/rcman/Cw1280h720q95gc/storage/files/images/2023/03/13/banka-5l7x_cover.jpg"
st.markdown(
    f"""
    <style>
    .stApp {{
        background-image: url("{background_image}");
        background-size: cover;
    }}
    .block-container {{
        background-color: rgba(0, 0, 0, 0.75);
        padding: 2rem;
        border-radius: 10px;
    }}
    h1, h2, h3, p, label, .stMarkdown {{
        color: white !important;
    }}
    .stSelectbox label, .stNumberInput label {{
        color: white !important;
    }}
    </style>
    """,
    unsafe_allow_html=True
)

# --- AUTHENTICATION ---
names = ["Admin"]
usernames = ["admin"]
passwords = ["admin"] 
hashed_passwords = stauth.Hasher(passwords).generate()

authenticator = stauth.Authenticate(
    names=names,
    usernames=usernames,
    passwords=hashed_passwords,
    cookie_name="bank_cookie",
    key="abcdef",
    cookie_expiry_days=0
)

name, authentication_status, username = authenticator.login("Login", "main")

if authentication_status == False:
    st.error("Username/password is incorrect")
elif authentication_status == None:
    st.warning("Please enter your username and password")

elif authentication_status:
    if st.sidebar.button("Logout"):
        st.session_state["authentication_status"] = None
        st.session_state["name"] = None
        st.session_state["username"] = None
        st.rerun()
    st.sidebar.title(f"Welcome {name}")
    
    # --- MODEL SELECTION ---
    st.sidebar.header("⚙️ Model Selection")
    models_dir = 'models'
    if os.path.exists(models_dir):
        model_files = [f for f in os.listdir(models_dir) if f.endswith('.joblib')]
    else:
        model_files = []

    if model_files:
        selected_model_name = st.sidebar.selectbox("Choose Model:", model_files)
        model_path = os.path.join(models_dir, selected_model_name)
        model = joblib.load(model_path)
        st.sidebar.success(f"Loaded: {selected_model_name}")
    else:
        st.sidebar.error("No models found. Please run main.py first.")
        model = None

    # --- NAVIGATION ---
    selected = option_menu(
        menu_title=None,
        options=["Prediction", "History"],
        icons=["cpu", "clock-history"],
        orientation="horizontal",
    )

    # --- PREDICTION PAGE ---
    if selected == "Prediction":
        st.title('🏦 Future Bank - Deposit Prediction')
        st.divider()

        with st.form("client_form"):
            col1, col2, col3 = st.columns(3)
            
            with col1:
                age = st.number_input("Age", 18, 100, 30)
                # Matches utils.py job_order
                job_opts = ['unknown','unemployed','student','retired','housemaid','services','blue-collar','technician','self-employed','management','admin.','entrepreneur']
                job = st.selectbox("Job", job_opts)
                
                # Alphabetical order for LabelEncoder
                marital = st.selectbox("Marital Status", ['divorced', 'married', 'single', 'unknown'])
                
                # Matches utils.py education_order
                edu_opts = ['illiterate','unknown','basic.4y','basic.6y','basic.9y','high.school','university.degree','professional.course']
                education = st.selectbox("Education", edu_opts)

            with col2:
                # Matches utils.py default/housing/loan order
                binary_opts = ['no','unknown','yes']
                default = st.selectbox("Credit Default?", binary_opts)
                housing = st.selectbox("Housing Loan?", binary_opts)
                loan = st.selectbox("Personal Loan?", binary_opts)
                
                # LabelBinarizer usually treats 2 classes alphabetically
                contact = st.selectbox("Contact Type", ['cellular', 'telephone'])
                
                duration = st.number_input("Last Contact Duration (sec)", 0, 5000, 200)

            with col3:
                # LabelEncoder sorts months alphabetically
                month_opts = ['apr', 'aug', 'dec', 'jul', 'jun', 'mar', 'may', 'nov', 'oct', 'sep']
                month = st.selectbox("Month", month_opts)
                
                # LabelEncoder sorts days alphabetically
                day_opts = ['fri', 'mon', 'thu', 'tue', 'wed']
                day_of_week = st.selectbox("Day of Week", day_opts)
                
                campaign = st.number_input("Campaign Contacts", 1, 50, 1)
                pdays = st.number_input("Pdays", 0, 999, 999)
                previous = st.number_input("Previous Contacts", 0, 10, 0)
                
                # Matches utils.py poutcome_order
                pout_opts = ['nonexistent','failure','success']
                poutcome = st.selectbox("Previous Outcome", pout_opts)
            
            st.subheader("Economic Indicators")
            ec1, ec2, ec3, ec4 = st.columns(4)
            emp_var_rate = ec1.number_input("Emp. Var. Rate", value=-1.8)
            cons_price_idx = ec2.number_input("Cons. Price Idx", value=92.893)
            cons_conf_idx = ec3.number_input("Cons. Conf. Idx", value=-46.2)
            euribor3m = ec4.number_input("Euribor 3m", value=1.313)

            submitted = st.form_submit_button("🔍 Predict")

        if submitted and model:
            try:
                # --- PREPROCESSING (Matching utils.py logic exactly) ---
                
                # 1. Mappings (Manually replicating Ordinal/Label Encoders)
                job_map = {v: i for i, v in enumerate(job_opts)}
                edu_map = {v: i for i, v in enumerate(edu_opts)}
                bin_map = {'no': 0.0, 'unknown': 1.0, 'yes': 2.0} # default, housing, loan
                pout_map = {'nonexistent': 0.0, 'failure': 1.0, 'success': 2.0}
                
                # Label Encoder Mappings (Alphabetical)
                marital_map = {'divorced': 0, 'married': 1, 'single': 2, 'unknown': 3}
                contact_map = {'cellular': 0, 'telephone': 1}
                month_map = {v: i for i, v in enumerate(sorted(month_opts))} # Alphabetical
                day_map = {v: i for i, v in enumerate(sorted(day_opts))}     # Alphabetical

                # 2. Construct Data
                input_data = {
                    'age': age,
                    'job': job_map[job],
                    'marital': marital_map[marital],
                    'education': edu_map[education],
                    'default': bin_map[default],
                    'housing': bin_map[housing],
                    'loan': bin_map[loan],
                    'contact': contact_map[contact],
                    'month': month_map[month],
                    'day_of_week': day_map[day_of_week],
                    'duration': duration,
                    'campaign': campaign,
                    'pdays': pdays,
                    'previous': previous,
                    'poutcome': pout_map[poutcome],
                    'emp.var.rate': emp_var_rate,
                    'cons.price.idx': cons_price_idx,
                    'cons.conf.idx': cons_conf_idx,
                    'euribor3m': euribor3m,
                    'duration_square': duration ** 2  # Feature Engineering from utils.py
                }

                # Create DataFrame
                df_input = pd.DataFrame([input_data])

                # 3. Prediction
                prediction = model.predict(df_input)[0]

                st.divider()
                if prediction == 1:
                    st.success("✅ RESULT: Client will SUBSCRIBE!")
                    st.balloons()
                else:
                    st.error("❌ RESULT: Client will NOT subscribe.")

                # Save history
                input_data['Prediction'] = "Yes" if prediction == 1 else "No"
                hist_df = pd.DataFrame([input_data])
                if os.path.exists('client_history.csv'):
                    hist_df.to_csv('client_history.csv', mode='a', header=False, index=False)
                else:
                    hist_df.to_csv('client_history.csv', index=False)

            except Exception as e:
                st.error(f"Error during prediction: {e}")
    
    # --- HISTORY PAGE ---
    elif selected == "History":
        st.title("📁 Client Data History")
        if os.path.exists('client_history.csv'):
            df_hist = pd.read_csv('client_history.csv')
            st.dataframe(df_hist)
        else:
            st.info("No data recorded yet.")