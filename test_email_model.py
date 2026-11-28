
import joblib
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

model = joblib.load("models/email_model.joblib")

email = "Congratulations! You won a free prize. Click this link to claim it."

prediction = model.predict([email])

print("Raw prediction:", prediction[0])
