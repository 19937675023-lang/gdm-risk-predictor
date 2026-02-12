# -------------------------
# GDM Risk Predictor Web App (Enhanced UI Version)
# -------------------------

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# -------------------------
# Page Config
# -------------------------
st.set_page_config(
    page_title="GDM Risk Predictor",
    layout="wide",
)

st.title("Gestational Diabetes Mellitus (GDM) Risk Predictor")
st.markdown(
    "Enter laboratory values below to estimate your **personalized GDM risk probability**."
)

st.markdown("---")

# -------------------------
# 1️⃣ Load and Train Model
# -------------------------
@st.cache_data
def load_and_train_model():

    file_path = "V2.xlsx"
    data = pd.read_excel(file_path)

    feature_cols = ['ALT', 'AST', 'ALB', 'TBIL', 'UREA', 'CREA', 'UA',
                    'WBC_blood', 'RBC_blood', 'HGB', 'PLT']

    X = data[feature_cols]
    y = data['GDM']

    X = X.apply(pd.to_numeric, errors='coerce')

    GDM_rows = data['GDM'] == 1
    non_GDM_rows = data['GDM'] == 0

    X.loc[GDM_rows, :] = X.loc[GDM_rows, :].fillna(X.loc[GDM_rows, :].median())
    X.loc[non_GDM_rows, :] = X.loc[non_GDM_rows, :].fillna(X.loc[non_GDM_rows, :].median())

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    return model, scaler, feature_cols, X


model, scaler, feature_cols, original_X = load_and_train_model()

# -------------------------
# 2️⃣ User Input Section
# -------------------------
st.subheader("Laboratory Input")

col1, col2, col3 = st.columns(3)

with col1:
    ALT = st.number_input("ALT", value=20.0)
    AST = st.number_input("AST", value=20.0)
    ALB = st.number_input("ALB", value=40.0)
    TBIL = st.number_input("TBIL", value=10.0)

with col2:
    UREA = st.number_input("UREA", value=4.0)
    CREA = st.number_input("CREA", value=60.0)
    UA = st.number_input("UA", value=250.0)
    WBC = st.number_input("WBC", value=7.0)

with col3:
    RBC = st.number_input("RBC", value=4.5)
    HGB = st.number_input("HGB", value=120.0)
    PLT = st.number_input("PLT", value=250.0)

st.markdown("---")

# -------------------------
# 3️⃣ Prediction
# -------------------------
if st.button("Predict GDM Risk"):

    input_data = np.array([[ALT, AST, ALB, TBIL, UREA, CREA, UA,
                            WBC, RBC, HGB, PLT]])

    input_scaled = scaler.transform(input_data)
    probability = model.predict_proba(input_scaled)[0, 1]

    # -------------------------
    # Modern Risk Display
    # -------------------------
    st.subheader("Risk Assessment")

    risk_percent = probability * 100

    if risk_percent < 30:
        risk_label = "Low Risk"
        color = "#2E8B57"
    elif risk_percent < 60:
        risk_label = "Moderate Risk"
        color = "#DAA520"
    else:
        risk_label = "Higher Risk"
        color = "#B22222"

    st.markdown(
        f"""
        <div style="
            padding: 20px;
            border-radius: 12px;
            background-color: {color}20;
            border-left: 8px solid {color};
        ">
        <h2 style="color:{color}; margin:0;">
            {risk_label}
        </h2>
        <h3 style="margin-top:8px;">
            Estimated Probability: {risk_percent:.1f}%
        </h3>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.progress(float(probability))

    st.markdown("---")

    # -------------------------
    # Feature Contributions
    # -------------------------
    coefficients = model.coef_[0]
    contributions = input_scaled[0] * coefficients

    total_abs = np.sum(np.abs(contributions))
    if total_abs == 0:
        contrib_percent = np.zeros_like(contributions)
    else:
        contrib_percent = 100 * contributions / total_abs

    contrib_dict = dict(zip(feature_cols, contrib_percent))

    positive_features = [(f, v) for f, v in contrib_dict.items() if v > 0]
    positive_features = sorted(
        positive_features,
        key=lambda x: abs(x[1]),
        reverse=True
    )[:3]

    display_names = [f[0].replace("_blood", "") for f in positive_features]
    values = [f[1] for f in positive_features]

    left_col, right_col = st.columns([2, 1])

    # ---------------- LEFT SIDE ----------------
    with left_col:

        st.subheader("Key Factors That May Be Contributing")

        dataset_means = original_X.mean()

        for feature, value in positive_features:

            clean_name = feature.replace("_blood", "")
            user_value = input_data[0][feature_cols.index(feature)]
            avg_value = dataset_means[feature]

            direction = "higher" if user_value > avg_value else "lower"

            st.markdown(f"### {clean_name}")
            st.write(
                f"Your {clean_name} appears slightly **{direction} than average** "
                f"based on our reference dataset."
            )

            if clean_name in ["UA", "UREA"]:
                st.write(
                    "Maintaining good hydration and moderating very salty or processed foods "
                    "may help support kidney function during pregnancy."
                )
                st.write(
                    "You may consider consulting your healthcare provider regarding kidney function results if abnormalities persist."
                )

            elif clean_name in ["ALT", "AST", "TBIL"]:
                st.write(
                    "A balanced diet with limited fried or heavily fatty foods "
                    "may help support liver health."
                )
                st.write(
                    "If levels remain elevated, consider discussing liver function testing with your physician."
                )

            elif clean_name in ["RBC", "HGB"]:
                st.write(
                    "Including iron-rich foods such as lean meats, beans, and leafy greens "
                    "may help maintain healthy blood levels during pregnancy."
                )

            elif clean_name == "WBC":
                st.write(
                    "Mild variations in white blood cell levels can occur during pregnancy. "
                    "Adequate rest, nutrition, and routine prenatal care are recommended."
                )

            st.markdown("---")

        st.subheader("General Pregnancy Health Recommendations")
        st.write("""
        • Maintain balanced meals with moderate carbohydrate portions  
        • Engage in light physical activity if approved by your provider  
        • Monitor weight gain gradually throughout pregnancy  
        • Attend regular prenatal appointments  
        """)

    # ---------------- RIGHT SIDE ----------------
    with right_col:

        st.subheader("Primary Risk Contributors")

        if len(values) > 0:

            fig_height = 1.2 + len(display_names) * 0.6
            fig, ax = plt.subplots(figsize=(4, fig_height))

            y_positions = np.arange(len(display_names))

            bars = ax.barh(
                y_positions,
                values,
                height=0.45
            )

            ax.set_yticks(y_positions)
            ax.set_yticklabels(display_names)

            ax.axvline(0)

            ax.set_xlabel("Relative Contribution (%)")
            ax.tick_params(axis='y', labelsize=9)

            # ✅ Remove unnecessary borders (modern clean look)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_visible(False)

            # Add slight padding so labels don't touch edge
            max_value = max(values)
            ax.set_xlim(0, max_value * 1.25)

            # Add percentage labels
            for i, bar in enumerate(bars):
                width = bar.get_width()
                ax.text(
                    width + max_value * 0.03,
                    bar.get_y() + bar.get_height() / 2,
                    f"{values[i]:.1f}%",
                    va='center'
                )

            ax.margins(y=0.15)

            st.pyplot(fig)

        else:
            st.write("No strong individual drivers identified.")

    st.markdown("---")
    st.caption(
        "*This tool is intended for research and educational purposes only. "
        " It does not replace professional medical advice."
    )
