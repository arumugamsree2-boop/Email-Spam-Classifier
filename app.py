import streamlit as st
import pickle
import matplotlib.pyplot as plt

# Load model
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

st.title("📧 Email Spam Classifier")

st.write("Enter an email message below to check whether it is Spam or Ham.")

# ---------------- Prediction ----------------

message = st.text_area("Enter Email Message")

if st.button("Predict"):

    if message:

        data = vectorizer.transform([message])

        prediction = model.predict(data)[0]

        if prediction == 1:
            result = "Spam 🚫"
        else:
            result = "Ham (Not Spam) ✅"

        st.success(result)


        # Email Statistics
        st.subheader("📊 Email Statistics")

        words = len(message.split())
        characters = len(message)

        fig, ax = plt.subplots()

        ax.bar(
            ["Words", "Characters"],
            [words, characters]
        )

        ax.set_ylabel("Count")
        ax.set_title("Email Content Analysis")

        st.pyplot(fig)


        # Prediction Visualization
        st.subheader("📈 Prediction Visualization")

        labels = ["Spam", "Ham"]

        if prediction == 1:
            values = [1,0]
        else:
            values = [0,1]

        fig2, ax2 = plt.subplots()

        ax2.pie(
            values,
            labels=labels,
            autopct="%1.1f%%"
        )

        ax2.set_title("Prediction Result")

        st.pyplot(fig2)


# ---------------- Accuracy Comparison ----------------

st.subheader("📊 Model Accuracy Comparison")

models = [
    "Naive Bayes",
    "Logistic Regression",
    "SVM"
]

accuracy = [
    0.9527,
    0.9527,
    0.9813
]


fig3, ax3 = plt.subplots()

ax3.bar(models, accuracy)

ax3.set_ylim(0,1)
ax3.set_ylabel("Accuracy")
ax3.set_title("Machine Learning Model Performance")


for i, value in enumerate(accuracy):
    ax3.text(
        i,
        value,
        f"{value*100:.2f}%",
        ha="center"
    )


st.pyplot(fig3)

# ---------------- Confusion Matrix ----------------

st.subheader("🔍 Confusion Matrix")

st.image(
    "confusion_matrix.png",
    caption="SVM Model Confusion Matrix"
)