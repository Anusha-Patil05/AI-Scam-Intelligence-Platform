
import joblib

model = joblib.load("models/sms_model.joblib")

print("SMS model loaded successfully!")
print("Model type:", type(model))

test_message = "Congratulations! You have won a free prize. Claim it now."

prediction = int(model.predict([test_message])[0])

print("Test message:", test_message)
print("Raw prediction:", prediction)

if prediction == 0:
    print("Result: Normal / Legitimate SMS")
elif prediction == 1:
    print("Result: Spam / Suspicious SMS")
else:
    print("Unexpected label:", prediction)
