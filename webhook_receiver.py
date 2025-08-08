from flask import Flask, request, jsonify

# Create a minimal Flask application
app = Flask(__name__)

@app.route('/')
def home():
    # A simple page to check if the deployment is live
    return "Webhook Receiver is Online. Ready for submission."

@app.route('/webhooks', methods=['POST'])
def handle_webhook():
    # This is the endpoint the hackathon will call
    
    # Get the data the hackathon sends
    data = request.get_json()
    
    # Print it to your server logs so you can see it worked
    print("--- WEBHOOK RECEIVED ---")
    print(data)
    print("------------------------")
    
    # Send back the required success message
    return jsonify({"status": "success", "message": "Webhook received successfully"}), 200